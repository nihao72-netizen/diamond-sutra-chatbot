// 저장한 판정 입력으로 다시 판정합니다. 답변은 그대로 두고 판정 조건(프롬프트·모델)만 바꿔 비교할 때 씁니다.
//
// 사용 예:
//   node rejudge.mjs saved-input.json                 ← 앱의 "판정 입력 JSON 복사"로 저장한 파일 하나
//   node rejudge.mjs saved-input.json --judge j2
//   node rejudge.mjs ../docs/runs/A-base.json --judge j2 --label A-base-j2   ← run-eval 결과 전체를 재판정
// 서버: --base/--model/--key 또는 LLM_BASE_URL/LLM_MODEL/LLM_API_KEY. 주소·키·모델명을 파일에 저장하지 않습니다(결과에는 모델명만 기록).
import { readFileSync, writeFileSync } from "node:fs";
import { judge } from "./src/judge.ts";
import { argValue, prdPass, ruleChecks, serverFromArgs, summarize } from "./eval-core.mjs";

const args = process.argv.slice(2);
const file = args[0];
if (!file || file.startsWith("--")) {
  console.error("사용: node rejudge.mjs <saved-input.json | runs/*.json> [--judge j1|j2] [--label 새이름] [--thinking]");
  process.exit(1);
}
const promptVersion = argValue(args, "judge", "j1");
const disableThinking = !args.includes("--thinking");
const cfg = serverFromArgs(args);
const data = JSON.parse(readFileSync(file, "utf8").replace(/^﻿/, ""));

async function once(input) {
  const rec = await judge(cfg, input, { disableThinking, promptVersion, signal: AbortSignal.timeout(120_000) });
  return { result: rec.result, promptVersion: rec.promptVersion, dropped: rec.dropped, ms: rec.ms };
}

if (!data.items) {
  // 판정 입력 하나 {question, chunks, answer}
  const out = await once(data);
  console.log(JSON.stringify({ model: cfg.model, ...out }, null, 2));
  process.exit(0);
}

// run-eval 결과 전체
const label = argValue(args, "label", `${data.label}-${promptVersion}`);
const items = [];
for (const old of data.items) {
  const item = structuredClone(old);
  delete item.judge;
  delete item.judgeError;
  if (item.answer?.trim() && !item.answerError) {
    try {
      item.judge = await once(item.judgeInput);
    } catch (e) {
      item.judgeError = e.message;
    }
  }
  item.rules = ruleChecks(item);
  item.prdPass = prdPass(item);
  items.push(item);
  const a = old.judge?.result;
  const b = item.judge?.result;
  const fmt = (j) => (j ? `${j.score}점 g=${+j.grounded} nh=${+j.noHalluc} c=${+j.cited} r=${+j.refusal}` : "오류");
  console.log(`${item.id}  ${old.judge?.promptVersion ?? "?"}: ${fmt(a)}  →  ${promptVersion}: ${fmt(b)}${item.judgeError ? ` (${item.judgeError})` : ""}`);
  if (b) console.log(`      ${b.comment}`);
}
const run = {
  ...data,
  label,
  rejudgedFrom: data.label,
  createdAt: new Date().toISOString(),
  model: cfg.model,
  settings: { ...data.settings, judgePrompt: promptVersion },
  items,
};
run.summary = summarize(run);
writeFileSync(`../docs/runs/${label}.json`, JSON.stringify(run, null, 2));
console.log("\n요약", JSON.stringify(run.summary));
console.log(`저장: docs/runs/${label}.json`);
