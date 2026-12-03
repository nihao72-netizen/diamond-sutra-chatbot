// docs/runs/*.json 여러 개를 표(마크다운)로 비교합니다.
// 사용: node compare-runs.mjs A-base A-base-r2 C-temp0 ...
import { readFileSync } from "node:fs";

const labels = process.argv.slice(2);
const runs = labels.map((l) => JSON.parse(readFileSync(`../docs/runs/${l}.json`, "utf8")));
const s = (r) => r.settings;
const row = (name, f) => `| ${name} | ${runs.map(f).join(" | ")} |`;

console.log(`| 항목 | ${labels.join(" | ")} |`);
console.log(`|---|${labels.map(() => "---").join("|")}|`);
console.log(row("답변 프롬프트", (r) => s(r).answerPrompt));
console.log(row("판정 프롬프트", (r) => s(r).judgePrompt));
console.log(row("temperature", (r) => s(r).temperature ?? "서버 기본"));
console.log(row("BM25 추가 불용어", (r) => s(r).bm25Stopwords.join(",") || "-"));
console.log(row("**PRD 통과(자동)**", (r) => `**${r.summary.prdPass}**`));
console.log(row("답 있음 grounded+cited", (r) => r.summary.answerGroundedCited));
console.log(row("경계 통과", (r) => r.summary.boundaryPass));
console.log(row("주제 밖 refusal", (r) => r.summary.offRefusal));
console.log(row("noHalluc=true", (r) => r.summary.noHallucTrue));
console.log(row("평균 판정 점수", (r) => r.summary.avgScore));
console.log(row("낯선 한자 답변 수(코드)", (r) => r.summary.strayHanAnswers));
console.log(row("잘못된 ID(코드)", (r) => r.summary.invalidIds));
console.log(row("판정 오류", (r) => r.summary.judgeErrors));

console.log(`\n| 질문 | ${labels.join(" | ")} |`);
console.log(`|---|${labels.map(() => "---").join("|")}|`);
for (const item of runs[0].items) {
  const cells = runs.map((r) => {
    const i = r.items.find((x) => x.id === item.id);
    const j = i?.judge?.result;
    const flags = [i?.prdPass ? "✅" : "❌", j ? `${j.score}` : "오류", j?.refusal ? "거절" : "", i?.rules.strayHan.length ? `한자:${i.rules.strayHan.join("")}` : ""];
    return flags.filter(Boolean).join(" ");
  });
  console.log(`| ${item.id} ${item.question} | ${cells.join(" | ")} |`);
}
