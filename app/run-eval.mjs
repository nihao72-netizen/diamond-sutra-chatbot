// 고정 질문 Q1~Q9를 앱과 같은 순서(임베딩 → 하이브리드 검색 → 답변 프롬프트 → 스트리밍 답변 → 판정)로 돌려 기록합니다.
// 한 번에 변수 하나만 바꿔 같은 질문으로 비교하기 위한 스크립트입니다.
//
// 사용 예:
//   node run-eval.mjs --label A-base
//   node run-eval.mjs --label B-prompt-v2 --prompt v2
//   node run-eval.mjs --label C-bm25-stop --bm25-stop 금강경
// 옵션: --prompt v1|v2  --judge j1|j2|j3  --bm25-stop 단어[,단어]  --temperature 0  --thinking(생각 모드 켬)  --only Q1,Q3
// 서버: --base/--model/--key 또는 LLM_BASE_URL/LLM_MODEL/LLM_API_KEY. 키는 결과 파일에 저장하지 않습니다.
// 결과: ../docs/runs/<label>.json
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { loadEmbedder, queryText } from "./embed-core.mjs";
import { buildBm25Index, hybridSearch } from "./src/hybrid.ts";
import { buildPrompt } from "./src/prompt.ts";
import { streamChat } from "./src/llm.ts";
import { judge } from "./src/judge.ts";
import { QUESTIONS, TYPE_LABEL, argValue, prdPass, ruleChecks, serverFromArgs, summarize } from "./eval-core.mjs";

const args = process.argv.slice(2);
const label = argValue(args, "label");
if (!label) {
  console.error("--label 이름을 주세요. 예: node run-eval.mjs --label A-base");
  process.exit(1);
}
const settings = {
  answerPrompt: argValue(args, "prompt", "v1"),
  judgePrompt: argValue(args, "judge", "j1"),
  bm25Stopwords: (argValue(args, "bm25-stop", "") || "").split(",").filter(Boolean),
  temperature: argValue(args, "temperature") === undefined ? undefined : Number(argValue(args, "temperature")),
  disableThinking: !args.includes("--thinking"),
  vectorK: 10,
  bm25K: 5,
  weakThreshold: 0.55,
};
const cfg = serverFromArgs(args);
const only = argValue(args, "only"); // 예: --only Q1,Q3

const store = JSON.parse(readFileSync("public/diamond-docs.json", "utf8"));
const docs = store.docs;
const index = buildBm25Index(docs, settings.bm25Stopwords);
const { embed } = await loadEmbedder();

const items = [];
for (const spec of QUESTIONS.filter((x) => !only || only.split(",").includes(x.id))) {
  const [qv] = await embed([queryText(spec.q)]);
  const { results, weak, topVectorScore } = hybridSearch(qv, spec.q, docs, index, settings);
  const messages = buildPrompt(spec.q, results, weak, new Date(), settings.answerPrompt);

  const item = {
    id: spec.id,
    type: spec.type,
    question: spec.q,
    search: {
      topVectorScore: +topVectorScore.toFixed(4),
      weak,
      results: results.map((r) => ({ id: r.chunk.id, method: r.method, score: +r.score.toFixed(4) })),
    },
  };

  const t0 = Date.now();
  let answer = "";
  try {
    await streamChat(cfg, messages, { onContent: (c) => (answer += c) }, {
      disableThinking: settings.disableThinking,
      temperature: settings.temperature,
      signal: AbortSignal.timeout(180_000),
    });
  } catch (e) {
    item.answerError = e.message;
  }
  item.answer = answer;
  item.answerMs = Date.now() - t0;
  item.judgeInput = {
    question: spec.q,
    chunks: results.map((r) => ({ id: r.chunk.id, section: r.chunk.section, text: r.chunk.text })),
    answer,
  };

  if (answer.trim() && !item.answerError) {
    try {
      const rec = await judge(cfg, item.judgeInput, {
        disableThinking: settings.disableThinking,
        promptVersion: settings.judgePrompt,
        signal: AbortSignal.timeout(120_000),
      });
      item.judge = { result: rec.result, promptVersion: rec.promptVersion, dropped: rec.dropped, ms: rec.ms };
    } catch (e) {
      item.judgeError = e.message;
    }
  }
  item.rules = ruleChecks(item);
  item.prdPass = prdPass(item);
  items.push(item);

  const j = item.judge?.result;
  console.log(
    `${spec.id} [${TYPE_LABEL[spec.type]}] ${spec.q}\n` +
      `  검색 1위 ${results[0].chunk.id} ${topVectorScore.toFixed(2)}${weak ? " (근거 약함)" : ""} · 답변 ${(item.answerMs / 1000).toFixed(1)}초 ${item.answerError ?? ""}\n` +
      `  답변: ${answer.replace(/\n/g, " ").slice(0, 160)}${answer.length > 160 ? "…" : ""}\n` +
      `  판정: ${j ? `${j.score}점 g=${j.grounded} nh=${j.noHalluc} c=${j.cited} r=${j.refusal} · ${j.comment}` : item.judgeError ?? "(생략)"}\n` +
      `  규칙: 인용 ${item.rules.citedIds.join(",") || "-"} · 잘못된 ID ${item.rules.invalidIds.length} · 낯선 한자 ${item.rules.strayHan.join("") || "-"} · PRD ${item.prdPass ? "통과" : "실패"}`,
  );
}

const run = { label, createdAt: new Date().toISOString(), model: cfg.model, settings, items };
run.summary = summarize(run);
mkdirSync("../docs/runs", { recursive: true });
writeFileSync(`../docs/runs/${label}.json`, JSON.stringify(run, null, 2));
console.log("\n요약", JSON.stringify(run.summary, null, 2));
console.log(`저장: docs/runs/${label}.json`);
