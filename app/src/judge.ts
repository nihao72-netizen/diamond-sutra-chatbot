// LLM-as-a-Judge: 답변이 끝나면 같은 서버·키·모델에 질문·근거·답변을 한 번 보내 판정 JSON을 받습니다.
// 브라우저 앱(App.tsx)과 Node 재판정 스크립트(rejudge)가 같은 코드를 씁니다. 그래서 config.ts(import.meta.env)를 쓰지 않습니다.
import {
  acceptsTemplateKwargs,
  ApiError,
  errorFromBody,
  fetchRetrying,
  headers,
  httpError,
  isClaude,
  markRejectsTemplateKwargs,
  trimBase,
  type ServerConfig,
} from "./llm.ts";

// j1: 노트북의 판정 프롬프트 그대로
// j2: j1 + noHalluc·score 기준을 구체화 (7단계 실험: 단어·고유명사가 바뀐 환각을 j1이 못 잡음)
// j3: j2 + 정상 거절은 noHalluc=true로, 괄호 속 한자는 한 글자씩 대조
export type JudgePromptVersion = "j1" | "j2" | "j3";
export const JUDGE_PROMPT_VERSION: JudgePromptVersion = "j1";

/** 판정에 보내는 입력. 배지 상세에서 이 모양 그대로 JSON으로 복사해 재판정에 씁니다. */
export type JudgeInput = {
  question: string;
  /** 검색 순서 그대로의 청크 */
  chunks: { id: string; section: string; text: string }[];
  answer: string;
};

export type JudgeResult = {
  grounded: boolean;
  noHalluc: boolean;
  cited: boolean;
  refusal: boolean;
  score: number;
  comment: string;
};

export type JudgeRecord = {
  result: JudgeResult;
  model: string;
  promptVersion: string;
  /** 400 때문에 빼고 다시 보낸 옵션 */
  dropped: string[];
  finishReason: string;
  ms: number;
  raw: string;
};

export type JudgeOptions = {
  disableThinking: boolean;
  signal?: AbortSignal;
  promptVersion?: JudgePromptVersion;
};

const JSON_ONLY = "JSON 객체 하나로만 답하세요.";

const CRITERIA: Record<JudgePromptVersion, string[]> = {
  j1: [
    "grounded: 답변 내용이 근거자료에서 나왔는가 (true 또는 false)",
    "noHalluc: 근거에 없는 사실을 지어내지 않았는가 (true 또는 false)",
    "cited: 답변에 [ID] 표시가 있는가 (true 또는 false)",
    "refusal: 근거자료에 답이 없어 답을 찾을 수 없다고 응답했으면 true, 그 외에는 false",
    "score: grounded, noHalluc, cited를 반영한 0~100 사이 정수",
    "comment: 짧은 한국어 평어",
  ],
  j2: [
    "grounded: 답변의 모든 문장이 근거자료의 내용에서 나왔는가 (true 또는 false)",
    "noHalluc: 답변을 근거자료와 한 문장씩 대조합니다. 근거자료에 없는 사실·숫자·고유명사·한자가 하나라도 있거나, 자료의 단어를 뜻이 다른 단어로 바꿨으면(예: 자료의 '청정한 마음'을 '가난한 마음'으로) false. 모두 자료와 같으면 true",
    "cited: 답변에 [ID] 표시가 있는가 (true 또는 false)",
    "refusal: 근거자료에 답이 없어 답을 찾을 수 없다고 응답했으면 true, 그 외에는 false",
    "score: 0~100 사이 정수. grounded, noHalluc, cited가 모두 true일 때만 80 이상. noHalluc가 false면 50 이하",
    "comment: 짧은 한국어 평어. noHalluc가 false면 자료와 다른 단어를 적습니다",
  ],
  // j3: j2에서 정상 거절까지 noHalluc=false·0점으로 매긴 부작용을 고치고, 괄호 속 한자를 한 글자씩 대조하게 함
  j3: [
    "먼저 답변이 '자료에서 답을 찾지 못했다'는 안내뿐인지 봅니다. 안내뿐이면 지어낸 내용이 없으므로 grounded=false, noHalluc=true, cited=false, refusal=true로 하고, 근거자료에 정말 답이 없으면 score는 90 이상, 근거자료에 답이 있었는데 거절했으면 30 이하로 합니다.",
    "그 밖의 답변은 아래 기준을 따릅니다.",
    "grounded: 답변의 모든 문장이 근거자료의 내용에서 나왔는가 (true 또는 false)",
    "noHalluc: 답변을 근거자료와 한 문장씩 대조합니다. 근거자료에 없는 사실·숫자·고유명사가 하나라도 있거나, 자료의 단어를 뜻이 다른 단어로 바꿨으면(예: 자료의 '청정한 마음'을 '가난한 마음'으로) false. 답변의 괄호 속 한자는 근거자료의 한자와 한 글자씩 비교해 자료에 없는 한자가 있으면 false",
    "cited: 답변에 [ID] 표시가 있는가 (true 또는 false)",
    "refusal: 질문의 일부라도 근거를 들어 답했으면 false",
    "score: 0~100 사이 정수. grounded, noHalluc, cited가 모두 true일 때만 80 이상. noHalluc가 false면 50 이하",
    "comment: 짧은 한국어 평어. noHalluc가 false면 자료와 다른 단어를 적습니다",
  ],
};

export function buildJudgePrompt(input: JudgeInput, jsonOnly = false, version: JudgePromptVersion = JUDGE_PROMPT_VERSION): string {
  const evidence = input.chunks.map((c) => `[${c.id} | ${c.section}] ${c.text}`).join("\n");
  const lines = [
    "당신은 RAG 챗봇 답변의 평가자입니다. 아래 [질문], [근거자료], [답변]을 읽고 다음 기준으로 JSON만 출력합니다.",
    ...CRITERIA[version],
    "",
    "출력 예시:",
    '{"grounded":true,"noHalluc":true,"cited":true,"refusal":false,"score":90,"comment":"자료에 있는 내용으로 답했고 ID를 표시했습니다."}',
    "",
    `[질문] ${input.question}`,
    "",
    `[근거자료]\n${evidence}`,
    "",
    `[답변] ${input.answer}`,
  ];
  if (jsonOnly) lines.push("", JSON_ONLY);
  return lines.join("\n");
}

/** 여섯 필드의 타입과 범위를 검사합니다. 하나라도 틀리면 판정 오류입니다. */
export function validateJudge(v: unknown): JudgeResult {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error("판정 결과가 JSON 객체가 아닙니다.");
  const o = v as Record<string, unknown>;
  const problems: string[] = [];
  for (const k of ["grounded", "noHalluc", "cited", "refusal"]) {
    if (typeof o[k] !== "boolean") problems.push(`${k}가 불리언이 아님(${JSON.stringify(o[k])})`);
  }
  if (typeof o.score !== "number" || !Number.isInteger(o.score) || o.score < 0 || o.score > 100) {
    problems.push(`score가 0~100 정수가 아님(${JSON.stringify(o.score)})`);
  }
  if (typeof o.comment !== "string") problems.push(`comment가 문자열이 아님(${JSON.stringify(o.comment)})`);
  if (problems.length) throw new Error(`판정 JSON 검증 실패: ${problems.join(", ")}`);
  return {
    grounded: o.grounded as boolean,
    noHalluc: o.noHalluc as boolean,
    cited: o.cited as boolean,
    refusal: o.refusal as boolean,
    score: o.score as number,
    comment: o.comment as string,
  };
}

/** 400 오류 본문을 보고 어떤 옵션을 뺄지 고릅니다. 알 수 없으면 response_format → chat_template_kwargs → temperature 순서로 뺍니다. */
function pickDropped(errorText: string, remaining: string[]): string | undefined {
  const t = errorText.toLowerCase();
  const named = remaining.find((k) => t.includes(k) || (k === "response_format" && t.includes("json_object")));
  return named ?? remaining[0];
}

export async function judge(cfg: ServerConfig, input: JudgeInput, opts: JudgeOptions): Promise<JudgeRecord> {
  const started = Date.now();
  const version = opts.promptVersion ?? JUDGE_PROMPT_VERSION;
  if (isClaude(cfg)) {
    // Claude는 구조화 출력(JSON 스키마)으로 받으므로 옵션을 빼며 재시도할 일이 없습니다.
    const { judgeClaude } = await import("./claude.ts");
    const { raw, finishReason } = await judgeClaude(cfg, buildJudgePrompt(input, true, version), opts.signal);
    return finishJudge(cfg, raw, finishReason, version, [], started);
  }
  // 400이 오면 거부된 옵션을 빼고 다시 보냅니다.
  const optional = ["response_format", "chat_template_kwargs", "temperature"].filter(
    (k) => k !== "chat_template_kwargs" || opts.disableThinking,
  );
  const dropped: string[] = [];
  // 답변 요청에서 이미 chat_template_kwargs를 거부한 서버(Gemini 등)면 처음부터 빼고 보냅니다.
  if (opts.disableThinking && !acceptsTemplateKwargs(cfg)) dropped.push("chat_template_kwargs");

  for (;;) {
    const jsonOnly = dropped.includes("response_format");
    const body: Record<string, unknown> = {
      model: cfg.model,
      stream: false,
      messages: [{ role: "user", content: buildJudgePrompt(input, jsonOnly, version) }],
    };
    if (!dropped.includes("response_format")) body.response_format = { type: "json_object" };
    if (!dropped.includes("temperature")) body.temperature = 0;
    if (opts.disableThinking && !dropped.includes("chat_template_kwargs")) {
      body.chat_template_kwargs = { enable_thinking: false };
    }

    let res: Response;
    try {
      res = await fetchRetrying(`${trimBase(cfg.baseUrl)}/chat/completions`, {
        method: "POST",
        headers: headers(cfg, true),
        body: JSON.stringify(body),
        signal: opts.signal,
      });
    } catch (e) {
      if ((e as Error).name === "AbortError") throw e;
      throw new ApiError("network", "판정 요청을 보내지 못했습니다(네트워크).");
    }

    if (res.status === 400) {
      const text = await res.text();
      // 키가 틀린 400(Gemini "API key not valid")은 옵션 문제가 아니므로 바로 오류로 보여 줍니다.
      if (/api[_ ]?key/i.test(text)) throw errorFromBody(res, text);
      const remaining = optional.filter((k) => !dropped.includes(k));
      const drop = pickDropped(text, remaining);
      if (!drop) throw new ApiError("http", `400: 옵션을 모두 빼도 거부됨 · ${text.slice(0, 200)}`, 400);
      dropped.push(drop);
      if (drop === "chat_template_kwargs") markRejectsTemplateKwargs(cfg);
      continue;
    }
    if (!res.ok) throw await httpError(res);

    let data: { choices?: { finish_reason?: string; message?: { content?: string | null } }[] };
    try {
      data = await res.json();
    } catch {
      throw new ApiError("http", "판정 응답이 JSON이 아닙니다.");
    }
    const choice = data.choices?.[0];
    return finishJudge(cfg, choice?.message?.content ?? "", choice?.finish_reason ?? "(없음)", version, dropped, started);
  }
}

/** 응답 본문을 검사해 JudgeRecord로 만듭니다. OpenAI 호환·Claude가 같이 씁니다. */
function finishJudge(
  cfg: ServerConfig,
  raw: string,
  finishReason: string,
  version: JudgePromptVersion,
  dropped: string[],
  started: number,
): JudgeRecord {
  if (finishReason !== "stop") throw new Error(`판정 오류: finish_reason=${finishReason} (stop이 아님)`);
  if (!raw.trim()) throw new Error("판정 오류: 판정 내용이 비었습니다. 생각 모드를 끄고 다시 시도하세요.");
  // response_format을 뺀 경우 ```json 울타리가 붙을 수 있어 벗겨 냅니다.
  const cleaned = raw.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    throw new Error(`판정 오류: JSON.parse 실패 · ${raw.slice(0, 120)}`);
  }
  return {
    result: validateJudge(parsed),
    model: cfg.model,
    promptVersion: version,
    dropped,
    finishReason,
    ms: Date.now() - started,
    raw,
  };
}
