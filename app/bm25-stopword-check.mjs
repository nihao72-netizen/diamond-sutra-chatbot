// BM25 추가 불용어 실험: 같은 질문 벡터로 검색만 두 번 돌려 BM25가 더한 청크와 기대 청크 포함 여부를 비교합니다(답변 모델 호출 없음).
// 사용: node bm25-stopword-check.mjs [단어=금강경]
import { readFileSync } from "node:fs";
import { loadEmbedder, queryText } from "./embed-core.mjs";
import { buildBm25Index, hybridSearch, tokenize } from "./src/hybrid.ts";
import { QUESTIONS } from "./eval-core.mjs";

const word = process.argv[2] ?? "금강경";
const docs = JSON.parse(readFileSync("public/diamond-docs.json", "utf8")).docs;
const base = buildBm25Index(docs);
const stop = buildBm25Index(docs, [word]);
const df = docs.filter((d) => tokenize(d.text).some((t) => t.includes(word))).length;
console.log(`"${word}"가 들어 있는 청크: ${df}/${docs.length}\n`);

const { embed } = await loadEmbedder();
let addedBase = 0;
let addedStop = 0;
for (const q of QUESTIONS) {
  const [qv] = await embed([queryText(q.q)]);
  const a = hybridSearch(qv, q.q, docs, base).results;
  const b = hybridSearch(qv, q.q, docs, stop).results;
  const bmA = a.filter((r) => r.method === "bm25").map((r) => r.chunk.id);
  const bmB = b.filter((r) => r.method === "bm25").map((r) => r.chunk.id);
  addedBase += bmA.length;
  addedStop += bmB.length;
  const has = (rs) => q.expect.map((id) => `${id}:${rs.some((r) => r.chunk.id === id) ? "O" : "X"}`).join(" ") || "-";
  console.log(`${q.id} ${q.q}`);
  console.log(`  BM25 토큰  기본 [${tokenize(q.q).join(", ")}]  →  불용어 [${tokenize(q.q, stop.extraStopwords).join(", ")}]`);
  console.log(`  BM25 추가  기본 ${bmA.join(",") || "-"} (${a.length}개)  →  불용어 ${bmB.join(",") || "-"} (${b.length}개)`);
  console.log(`  기대 청크  기본 ${has(a)}  →  불용어 ${has(b)}`);
}
console.log(`\nBM25가 더한 청크 합계: 기본 ${addedBase}개 → 불용어 ${addedStop}개`);
