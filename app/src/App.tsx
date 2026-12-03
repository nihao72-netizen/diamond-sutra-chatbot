import { useEffect, useMemo, useRef, useState } from "react";
import { ANSWER_TEMPERATURE, APP_NAME, BM25_EXTRA_STOPWORDS, DEFAULT_BASE_URL, DEFAULT_MODEL, DOCS_URL, guessPreset, PRESETS, recommendModel, type PresetId } from "./config";
import { getEmbedder, type LoadProgress } from "./embed";
import { buildBm25Index, hybridSearch, type Chunk, type SearchResult } from "./hybrid";
import { judge, JUDGE_PROMPT_VERSION, type JudgeInput, type JudgeRecord } from "./judge";
import { ApiError, isChatModel, isModelUnavailable, listModels, probeModel, streamChat, suggestedModel, type ServerConfig } from "./llm";
import { buildPrompt, PROMPT_VERSION } from "./prompt";

type Stage = "embed" | "search" | "generate";
type TurnStatus = "running" | "done" | "stopped" | "cut" | "error";

/** 판정 상태. 판정이 실패해도 답변(turn.answer)은 그대로 남습니다. */
type JudgeState =
  | { state: "skipped"; reason: string }
  | { state: "running"; input: JudgeInput }
  | { state: "done"; input: JudgeInput; record: JudgeRecord }
  | { state: "error"; input: JudgeInput; message: string };

type Turn = {
  id: number;
  question: string;
  stage: Stage;
  status: TurnStatus;
  answer: string;
  reasoning: string;
  results: SearchResult[];
  weak: boolean;
  topScore: number;
  error?: string;
  slowNotice?: boolean;
  judge?: JudgeState;
};

const JUDGE_TIMEOUT_MS = 120_000; // 판정 응답을 기다리는 최대 시간

type Conn =
  | { state: "idle" }
  | { state: "checking" }
  | {
      state: "ok";
      models: string[];
      recommended?: string;
      hidden: number;
      changed?: { from: string; to: string };
      /** 짧은 요청에 실제로 답한 모델 */
      verified?: string;
      /** 목록에는 있었지만 답하지 않아 뺀 모델 */
      failed: string[];
      probeError?: string;
    }
  | { state: "error"; message: string };

const SAMPLE_QUESTIONS = [
  "금강경 사구게가 뭐야?",
  "금강경은 누가 한문으로 번역했어?",
  "응무소주이생기심은 무슨 뜻이야?",
  "내일 날씨 어때?",
];

const NO_FIRST_BYTE_NOTICE_MS = 45_000; // 이 시간 동안 아무 응답이 없으면 '응답 없음' 안내
const HARD_TIMEOUT_MS = 180_000; // 이 시간이 지나도 응답이 없으면 중단

const stageLabel: Record<Stage, string> = { embed: "질문 임베딩", search: "검색", generate: "답변 생성" };

declare global {
  interface Window {
    questionVector?: number[];
  }
}

export default function App() {
  const [baseUrl, setBaseUrl] = useState(() => localStorage.getItem("baseUrl") ?? DEFAULT_BASE_URL);
  const [model, setModel] = useState(() => localStorage.getItem("model") ?? DEFAULT_MODEL);
  const [apiKey, setApiKey] = useState(""); // 키는 저장하지 않습니다.
  const [presetId, setPresetId] = useState<PresetId>(
    () => (localStorage.getItem("preset") as PresetId | null) ?? guessPreset(localStorage.getItem("baseUrl") ?? DEFAULT_BASE_URL),
  );
  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];
  const [thinkingOff, setThinkingOff] = useState(true);
  const [manualModel, setManualModel] = useState(false); // 목록 대신 모델명을 직접 입력
  // 생각 모드 끄기(chat_template_kwargs)는 vLLM(Qwen)에서만 보냅니다.
  const disableThinking = preset.thinkingToggle && thinkingOff;
  const [conn, setConn] = useState<Conn>({ state: "idle" });

  const [docs, setDocs] = useState<Chunk[] | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [progress, setProgress] = useState<Record<string, LoadProgress>>({});
  const [embedReady, setEmbedReady] = useState(false);

  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<{ message: string; retry: () => void } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const turnId = useRef(0);
  const bottomRef = useRef<HTMLDivElement>(null);

  const cfg: ServerConfig = { baseUrl, apiKey, model };
  const index = useMemo(() => (docs ? buildBm25Index(docs, BM25_EXTRA_STOPWORDS) : null), [docs]);

  useEffect(() => localStorage.setItem("baseUrl", baseUrl), [baseUrl]);
  useEffect(() => localStorage.setItem("model", model), [model]);
  useEffect(() => localStorage.setItem("preset", presetId), [presetId]);

  /** 서버 종류를 바꿉니다. 지금 주소·모델명은 이전 종류 이름으로 기억해 두고, 키는 비웁니다(다른 서버로 키가 가지 않도록). */
  function choosePreset(id: PresetId) {
    if (id === presetId) return;
    localStorage.setItem(`server:${presetId}`, JSON.stringify({ baseUrl, model }));
    const next = PRESETS.find((p) => p.id === id)!;
    let saved: { baseUrl?: string; model?: string } = {};
    try {
      saved = JSON.parse(localStorage.getItem(`server:${id}`) ?? "{}");
    } catch {
      /* 저장값이 깨졌으면 기본값을 씁니다. */
    }
    setPresetId(id);
    setBaseUrl(saved.baseUrl || next.baseUrl);
    setModel(saved.model ?? next.model);
    setApiKey("");
    setConn({ state: "idle" });
    setBanner(null);
  }

  useEffect(() => {
    fetch(DOCS_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((j: { docs: Chunk[] }) => setDocs(j.docs))
      .catch((e) => setDocsError(`벡터스토어(diamond-docs.json)를 불러오지 못했습니다: ${e.message}`));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  async function checkConnection() {
    setConn({ state: "checking" });
    try {
      const models = await listModels(cfg);
      // 글로 답하지 못하는 모델(음성·이미지·임베딩 등)은 목록에서 뺍니다.
      const filtered = models.filter(isChatModel);
      let usable = filtered;
      // 지금 모델명이 목록에 없으면 추천 모델(없으면 목록 첫 번째)로 바꿉니다.
      let chosen = usable.includes(model) ? model : (recommendModel(preset, usable) ?? usable[0] ?? model);
      // OpenAI·Gemini는 목록에 있어도 막힌 모델이 있어, 짧은 요청으로 실제로 답하는지 확인합니다(최대 3개 시도).
      // vLLM은 띄운 모델만, Claude는 키로 쓸 수 있는 모델만 목록에 나오므로 확인하지 않습니다.
      const failed: { model: string; message: string }[] = [];
      let verified: string | undefined;
      let probeError: string | undefined;
      if ((preset.id === "gemini" || preset.id === "openai") && chosen) {
        for (let i = 0; i < 3 && chosen; i++) {
          try {
            await probeModel({ ...cfg, model: chosen });
            verified = chosen;
            break;
          } catch (e) {
            const message = e instanceof ApiError ? e.message : String(e);
            if (!isModelUnavailable(e)) {
              probeError = message; // 429·503·네트워크: 모델 탓이 아니므로 다른 모델로 넘어가지 않습니다.
              break;
            }
            failed.push({ model: chosen, message });
            usable = usable.filter((m) => m !== chosen);
            const hint = suggestedModel(message);
            chosen = (hint && usable.includes(hint) ? hint : undefined) ?? recommendModel(preset, usable) ?? usable[0];
          }
        }
      }
      const recommended = verified ?? recommendModel(preset, usable);
      // 추천(또는 응답 확인된) 모델을 목록 맨 위에 둡니다.
      if (recommended) usable = [recommended, ...usable.filter((m) => m !== recommended)];
      if (chosen && chosen !== model) setModel(chosen);
      setManualModel(false);
      setConn({
        state: "ok",
        models: usable,
        recommended,
        hidden: models.length - filtered.length,
        changed: chosen && chosen !== model ? { from: model, to: chosen } : undefined,
        verified,
        failed: failed.map((f) => f.model),
        probeError: probeError ?? (failed.length && !verified ? failed[failed.length - 1].message : undefined),
      });
      setBanner(null);
    } catch (e) {
      const message = e instanceof ApiError ? e.message : String(e);
      setConn({ state: "error", message });
      setBanner({ message, retry: checkConnection });
    }
  }

  const update = (id: number, patch: Partial<Turn> | ((t: Turn) => Partial<Turn>)) =>
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...(typeof patch === "function" ? patch(t) : patch) } : t)));

  async function ask(question: string) {
    const q = question.trim();
    if (!q || busy || !docs || !index) return;
    const id = ++turnId.current;
    setTurns((ts) => [
      ...ts,
      { id, question: q, stage: "embed", status: "running", answer: "", reasoning: "", results: [], weak: false, topScore: 0 },
    ]);
    setInput("");
    setBusy(true);
    setBanner(null);
    const controller = new AbortController();
    abortRef.current = controller;
    let noticeTimer: number | undefined;
    let hardTimer: number | undefined;
    let timedOut = false;
    let answerText = "";
    let found: SearchResult[] = [];
    let finished = false;

    try {
      // 1) 질문 임베딩 (첫 질문에서 모델을 내려받습니다)
      const embedder = await getEmbedder((p) => setProgress((prev) => ({ ...prev, [p.file]: p })));
      setEmbedReady(true);
      const qv = await embedder.embedQuery(q);
      window.questionVector = qv;
      console.log("questionVector", qv);
      console.log("questionVector JSON", JSON.stringify(qv));

      // 2) 하이브리드 검색
      update(id, { stage: "search" });
      const { results, weak, topVectorScore } = hybridSearch(qv, q, docs, index);
      found = results;
      update(id, { results, weak, topScore: topVectorScore, stage: "generate" });

      // 3) 스트리밍 답변
      const messages = buildPrompt(q, results, weak);
      noticeTimer = window.setTimeout(() => update(id, { slowNotice: true }), NO_FIRST_BYTE_NOTICE_MS);
      hardTimer = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, HARD_TIMEOUT_MS);
      await streamChat(
        cfg,
        messages,
        {
          onFirstByte: () => {
            clearTimeout(noticeTimer);
            clearTimeout(hardTimer);
            update(id, { slowNotice: false });
          },
          onContent: (c) => {
            answerText += c;
            update(id, (t) => ({ answer: t.answer + c }));
          },
          onReasoning: (r) => update(id, (t) => ({ reasoning: t.reasoning + r })),
        },
        { disableThinking, temperature: ANSWER_TEMPERATURE, signal: controller.signal },
      );
      update(id, { status: "done" });
      finished = true;
    } catch (e) {
      // 중지·오류가 나도 그때까지의 답변과 출처는 그대로 둡니다.
      if ((e as Error).name === "AbortError") {
        update(id, timedOut ? { status: "error", error: "응답 없음: 시간 안에 서버가 응답하지 않았습니다." } : { status: "stopped" });
      } else if (e instanceof ApiError && e.kind === "stream") {
        update(id, { status: "cut", error: e.message });
      } else {
        const message = e instanceof ApiError ? e.message : `오류: ${(e as Error).message}`;
        update(id, { status: "error", error: message });
        if (e instanceof ApiError && (e.kind === "network" || e.status === 401)) {
          setBanner({ message, retry: () => ask(q) });
        }
      }
    } finally {
      clearTimeout(noticeTimer);
      clearTimeout(hardTimer);
    }

    // 4) 판정: 답변이 끝까지 온 경우에만 같은 서버·키·모델로 보냅니다.
    if (finished && answerText.trim()) {
      await runJudge(id, {
        question: q,
        chunks: found.map((r) => ({ id: r.chunk.id, section: r.chunk.section, text: r.chunk.text })),
        answer: answerText,
      });
    } else {
      update(id, { judge: { state: "skipped", reason: finished ? "빈 답변이라 판정하지 않았습니다." : "답변이 끝나지 않아 판정하지 않았습니다." } });
    }
    abortRef.current = null;
    setBusy(false);
  }

  /** 판정 요청. 실패하면 judgeError를 표시하고 답변은 그대로 둡니다. 배지의 '다시 판정'에서도 부릅니다. */
  async function runJudge(id: number, input: JudgeInput) {
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    update(id, { judge: { state: "running", input } });
    let timedOut = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, JUDGE_TIMEOUT_MS);
    try {
      const record = await judge(cfg, input, { disableThinking, signal: controller.signal });
      update(id, { judge: { state: "done", input, record } });
    } catch (e) {
      const message =
        (e as Error).name === "AbortError"
          ? timedOut
            ? `판정 시간 초과(${JUDGE_TIMEOUT_MS / 1000}초)`
            : "판정 중지됨"
          : (e as Error).message;
      update(id, { judge: { state: "error", input, message } });
    } finally {
      clearTimeout(timer);
      abortRef.current = null;
      setBusy(false);
    }
  }

  const progressList = Object.values(progress);

  return (
    <div className="page">
      <header className="hero">
        <h1>{APP_NAME}</h1>
        <p className="lead">
          『금강경(금강반야바라밀경)』에 관한 질문에 <b>공개 백과 자료</b>로 답하고, 답변마다 근거가 된 원문 출처를 보여 줍니다.
        </p>
        <ul className="scope">
          <li><b>대상</b> 금강경을 처음 접하는 사람부터 불교를 공부하는 사람까지</li>
          <li><b>자료 범위</b> 한국민족문화대백과사전(금강경·아상·무주상보시·금강경오가해설의), 한국어 위키백과(금강반야바라밀경)에서 뽑은 15개 조각</li>
          <li><b>범위 밖 질문</b> 자료에 답이 없으면 지어내지 않고 "찾지 못했습니다"라고 안내합니다. 수행 지도·신앙 상담은 하지 않습니다.</li>
        </ul>
      </header>

      {banner && (
        <div className="banner" role="alert">
          <span>{banner.message}</span>
          <button onClick={banner.retry}>재시도</button>
        </div>
      )}

      <section className="panel settings">
        <h2>API 서버 연결</h2>
        <div className="presets" role="radiogroup" aria-label="서버 종류">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              role="radio"
              aria-checked={p.id === presetId}
              className={p.id === presetId ? "preset active" : "preset"}
              onClick={() => choosePreset(p.id)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <ul className="preset-help">
          {preset.help.map((line) => (
            <li key={line}>{line}</li>
          ))}
          <li>
            키는 이 탭의 메모리에만 두고 저장하지 않으며, 고른 API 서버로만 보냅니다. 서버 종류를 바꾸면 키 칸이 비워집니다. 공개 서비스라면 키는
            브라우저가 아니라 서버에 둬야 하니, 수업용으로 사용 한도를 낮게 건 키를 쓰세요.
          </li>
        </ul>
        <div className="grid">
          <label>
            주소
            <input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder={preset.baseUrl || "https://…/v1"} />
          </label>
          <label>
            {preset.keyLabel}
            <input
              type="password"
              autoComplete="off"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={preset.keyPlaceholder}
            />
          </label>
          <label>
            모델명{" "}
            {conn.state === "ok" && !manualModel && conn.models.length > 0 && (
              <small>
                (쓸 수 있는 모델 {conn.models.length}개{conn.hidden > 0 && ` · 음성·이미지·임베딩 모델 ${conn.hidden}개 숨김`}
                {conn.failed.length > 0 && ` · 응답 없어 뺀 모델: ${conn.failed.join(", ")}`})
              </small>
            )}
            {conn.state === "ok" && !manualModel && conn.models.length > 0 ? (
              <select
                value={model}
                onChange={(e) => (e.target.value === "__manual__" ? setManualModel(true) : setModel(e.target.value))}
              >
                {!conn.models.includes(model) && <option value={model}>{model || "(모델을 고르세요)"}</option>}
                {conn.models.map((m) => (
                  <option key={m} value={m}>
                    {m === conn.verified ? `★ ${m} (응답 확인됨)` : m === conn.recommended ? `★ ${m} (추천)` : m}
                  </option>
                ))}
                <option value="__manual__">직접 입력…</option>
              </select>
            ) : (
              <input value={model} onChange={(e) => setModel(e.target.value)} placeholder="「연결 확인」을 누르면 목록에서 고를 수 있습니다" />
            )}
          </label>
        </div>
        <div className="row">
          {preset.thinkingToggle && (
            <label className="check">
              <input type="checkbox" checked={thinkingOff} onChange={(e) => setThinkingOff(e.target.checked)} />
              생각 모드 끄기 (Qwen3.5: 빠르게 답함)
            </label>
          )}
          <button onClick={checkConnection} disabled={conn.state === "checking"}>
            {conn.state === "checking" ? "확인 중…" : "연결 확인"}
          </button>
          <ConnStatus conn={conn} model={model} onRetry={checkConnection} />
        </div>
      </section>

      <section className="panel status">
        <span className={docs ? "ok" : docsError ? "bad" : ""}>
          자료: {docs ? `${docs.length}개 조각 로드됨` : docsError ?? "불러오는 중…"}
        </span>
        <span className={embedReady ? "ok" : ""}>
          임베딩 모델: {embedReady ? "준비됨" : progressList.length ? "내려받는 중" : "첫 질문 때 내려받습니다(약 200MB)"}
        </span>
        <span className="muted small">
          답변 설정: 프롬프트 {PROMPT_VERSION} · temperature {presetId === "claude" ? "보내지 않음(Claude)" : ANSWER_TEMPERATURE} · BM25 제외어 {BM25_EXTRA_STOPWORDS.join(", ")} · 판정 프롬프트 {JUDGE_PROMPT_VERSION}
        </span>
        {progressList.map((p) => (
          <div key={p.file} className="progress">
            <span>
              {p.file} {p.cached ? "(캐시 사용)" : ""}
            </span>
            <progress value={p.loaded} max={p.total || p.loaded || 1} />
            <span>
              {(p.loaded / 1e6).toFixed(1)}
              {p.total ? ` / ${(p.total / 1e6).toFixed(1)}` : ""}MB
            </span>
          </div>
        ))}
      </section>

      <main className="chat">
        {turns.length === 0 && (
          <div className="samples">
            {SAMPLE_QUESTIONS.map((s) => (
              <button key={s} onClick={() => ask(s)} disabled={!docs || busy}>
                {s}
              </button>
            ))}
          </div>
        )}
        {turns.map((t) => (
          <TurnView key={t.id} turn={t} busy={busy} onRejudge={(input) => runJudge(t.id, input)} />
        ))}
        <div ref={bottomRef} />
      </main>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="금강경에 대해 물어보세요"
          disabled={!docs}
        />
        {busy ? (
          <button type="button" className="stop" onClick={() => abortRef.current?.abort()}>
            중지
          </button>
        ) : (
          <button type="submit" disabled={!input.trim() || !docs}>
            보내기
          </button>
        )}
      </form>
    </div>
  );
}

function ConnStatus({ conn, model, onRetry }: { conn: Conn; model: string; onRetry: () => void }) {
  if (conn.state === "idle") return <span className="muted">연결을 확인하지 않았습니다.</span>;
  if (conn.state === "checking") return <span className="muted">확인 중…</span>;
  if (conn.state === "error")
    return (
      <span className="bad">
        연결 실패 <button className="link" onClick={onRetry}>재시도</button>
      </span>
    );
  return (
    <span>
      <span className="ok">연결됨</span>
      {" · "}
      {conn.verified === model ? (
        <span className="ok">
          모델 응답 확인됨
          {conn.changed && model === conn.changed.to && ` (쓸 수 없는 "${conn.changed.from || "빈 칸"}" 대신 이 모델로 바꿈)`}
        </span>
      ) : conn.probeError && conn.models.includes(model) ? (
        <span className="bad">모델 응답 확인 실패: {conn.probeError}</span>
      ) : conn.models.includes(model) ? (
        <span className="ok">
          모델 일치
          {conn.changed && model === conn.changed.to && ` (쓸 수 없는 "${conn.changed.from || "빈 칸"}" 대신 추천 모델로 바꿈)`}
        </span>
      ) : !model.trim() ? (
        <span className="bad">모델명 칸에서 목록({conn.models.length}개) 중 하나를 고르세요</span>
      ) : (
        <span className="bad" title={conn.models.join(", ")}>
          모델명 불일치: 쓸 수 있는 목록에 "{model}"이 없습니다. 모델명 칸에서 ★추천 모델을 고르세요.
        </span>
      )}
    </span>
  );
}

const statusText: Record<TurnStatus, string> = {
  running: "",
  done: "",
  stopped: "중지됨: 여기까지 받은 답변입니다.",
  cut: "응답이 중단됨",
  error: "오류",
};

function TurnView({ turn: t, busy, onRejudge }: { turn: Turn; busy: boolean; onRejudge: (input: JudgeInput) => void }) {
  return (
    <article className="turn">
      <div className="question">{t.question}</div>
      <div className="answer">
        <Stages turn={t} />
        {t.weak && t.results.length > 0 && (
          <div className="warn">
            ⚠ 근거가 약함: 가장 가까운 자료의 유사도가 {t.topScore.toFixed(2)}로 기준(0.55)보다 낮습니다.
          </div>
        )}
        {t.slowNotice && <div className="warn">응답 없음: 모델이 생각 중일 수 있으니 잠시 기다립니다…</div>}
        {t.reasoning && (
          <details className="reasoning">
            <summary>모델의 생각 ({t.reasoning.length}자)</summary>
            <pre>{t.reasoning}</pre>
          </details>
        )}
        {t.answer && <p className="text">{renderWithIds(t.answer)}</p>}
        {t.status !== "running" && t.status !== "done" && (
          <div className="bad small">
            {statusText[t.status]}
            {t.error ? ` · ${t.error}` : ""}
          </div>
        )}
        {t.judge && <JudgeBadge judge={t.judge} busy={busy} onRejudge={onRejudge} />}
        {t.results.length > 0 && <Sources results={t.results} answer={t.answer} />}
      </div>
    </article>
  );
}

function Stages({ turn: t }: { turn: Turn }) {
  const order: Stage[] = ["embed", "search", "generate"];
  const cur = order.indexOf(t.stage);
  return (
    <ol className="stages">
      {order.map((s, i) => {
        const state = i < cur || (i === cur && t.status === "done") ? "done" : i === cur && t.status === "running" ? "now" : i === cur ? "stopped" : "todo";
        return (
          <li key={s} className={state}>
            {stageLabel[s]}
          </li>
        );
      })}
      {t.judge && t.judge.state !== "skipped" && (
        <li className={t.judge.state === "running" ? "now" : t.judge.state === "done" ? "done" : "stopped"}>판정</li>
      )}
    </ol>
  );
}

/** 답변 속 [GK-001] 표시를 강조합니다. */
function renderWithIds(text: string) {
  return text.split(/(\[GK-\d{3}\])/g).map((part, i) =>
    /^\[GK-\d{3}\]$/.test(part) ? (
      <mark key={i} className="cite">
        {part}
      </mark>
    ) : (
      part
    ),
  );
}

function Sources({ results, answer }: { results: SearchResult[]; answer: string }) {
  const [open, setOpen] = useState<string | null>(null);
  const cited = new Set([...answer.matchAll(/\[(GK-\d{3})\]/g)].map((m) => m[1]));
  const sorted = [...results].sort((a, b) => Number(cited.has(b.chunk.id)) - Number(cited.has(a.chunk.id)));
  const selected = results.find((r) => r.chunk.id === open);
  return (
    <div className="sources">
      <div className="small muted">
        검색된 자료 {results.length}개 · 답변에서 인용 {cited.size}개 (칩을 누르면 상세)
      </div>
      <div className="chips">
        {sorted.map((r) => (
          <button
            key={r.chunk.id}
            className={`chip ${cited.has(r.chunk.id) ? "cited" : ""} ${open === r.chunk.id ? "active" : ""}`}
            onClick={() => setOpen(open === r.chunk.id ? null : r.chunk.id)}
            title={r.chunk.section}
          >
            {r.chunk.id}
            <span className={`method ${r.method}`}>{r.method}</span>
            <span className="score">{r.score.toFixed(2)}</span>
          </button>
        ))}
      </div>
      {selected && (
        <div className="source-detail">
          <div>
            <b>{selected.chunk.id}</b> · {selected.chunk.section}
          </div>
          <div className="small muted">
            검색 방식: {selected.method === "vector" ? "벡터(코사인 유사도)" : "BM25(추가 후보 중 최고점 대비)"} · 점수 {selected.score.toFixed(4)}
          </div>
          <p>{selected.chunk.text}</p>
          <a href={selected.chunk.url} target="_blank" rel="noreferrer">
            원문 보기 ↗
          </a>
        </div>
      )}
    </div>
  );
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // http 주소처럼 clipboard API를 못 쓰면 임시 textarea로 복사합니다.
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}

const FIELD_LABEL: Record<"grounded" | "noHalluc" | "cited" | "refusal", string> = {
  grounded: "근거에서 나옴",
  noHalluc: "지어내지 않음",
  cited: "[ID] 표시",
  refusal: "답 없음 안내",
};

function JudgeBadge({ judge: j, busy, onRejudge }: { judge: JudgeState; busy: boolean; onRejudge: (input: JudgeInput) => void }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);

  if (j.state === "skipped") return <div className="judge muted small">판정 생략: {j.reason}</div>;
  if (j.state === "running") return <div className="judge"><span className="badge pending">판정 중…</span></div>;

  const copy = async (label: string, value: unknown) => {
    const ok = await copyText(JSON.stringify(value, null, 2));
    setCopied(ok ? `${label} 복사됨` : "복사 실패");
    window.setTimeout(() => setCopied(null), 2000);
  };
  const copyButtons = (
    <span className="copy-buttons">
      {j.state === "done" && (
        <button className="small-btn" onClick={() => copy("판정 결과", { ...j.record.result, model: j.record.model, promptVersion: j.record.promptVersion, dropped: j.record.dropped })}>
          판정 결과 JSON 복사
        </button>
      )}
      <button className="small-btn" onClick={() => copy("판정 입력", j.input)}>
        판정 입력 JSON 복사
      </button>
      {copied && <span className="muted small">{copied}</span>}
    </span>
  );

  if (j.state === "error")
    return (
      <div className="judge">
        <span className="badge bad-badge">judgeError</span> <span className="bad small">{j.message}</span>
        <div className="judge-actions">
          <button className="small-btn" disabled={busy} onClick={() => onRejudge(j.input)}>
            다시 판정
          </button>
          {copyButtons}
        </div>
      </div>
    );

  const r = j.record.result;
  const level = r.score >= 80 ? "good" : r.score >= 50 ? "mid" : "low";
  return (
    <div className="judge">
      <button className={`badge ${level}`} onClick={() => setOpen(!open)} title="눌러서 판정 상세 보기">
        자동 판정 {r.score}점{r.refusal ? " · 거절" : ""}
      </button>{" "}
      <span className="small">{r.comment}</span>
      {open && (
        <div className="judge-detail">
          <ul className="fields">
            {(Object.keys(FIELD_LABEL) as (keyof typeof FIELD_LABEL)[]).map((k) => (
              <li key={k} className={k === "refusal" ? "" : r[k] ? "ok" : "bad"}>
                <code>{k}</code> {r[k] ? "true" : "false"} <span className="muted">({FIELD_LABEL[k]})</span>
              </li>
            ))}
            <li>
              <code>score</code> {r.score}
            </li>
          </ul>
          <div className="small muted">
            판정 모델 {j.record.model} · 판정 프롬프트 {j.record.promptVersion} · {(j.record.ms / 1000).toFixed(1)}초 · finish_reason={j.record.finishReason}
            {j.record.dropped.length > 0 && ` · 400 때문에 뺀 옵션: ${j.record.dropped.join(", ")}`}
          </div>
          <div className="small muted">※ cited는 [ID] 표시가 있는지만 봅니다. 그 ID가 실제 근거인지는 출처 칩을 열어 직접 대조하세요.</div>
          <div className="judge-actions">
            <button className="small-btn" disabled={busy} onClick={() => onRejudge(j.input)}>
              다시 판정
            </button>
            {copyButtons}
          </div>
        </div>
      )}
    </div>
  );
}
