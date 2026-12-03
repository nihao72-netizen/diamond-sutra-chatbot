// 검색 점검 스크립트
//   node check-retrieval.mjs "질문1" "질문2" ...   → 질문마다 상위 10개(+11위) 청크 ID와 코사인 유사도
//   node check-retrieval.mjs --compare "앱에 보낸 질문" → public/question-vector.json(브라우저 벡터)과 Node 벡터 비교
//   node check-retrieval.mjs --hybrid [--vector-k 5|10|all] "질문" ... → 벡터 + BM25 하이브리드 결과와 검색 방식
import { readFileSync, existsSync } from "node:fs";
import { loadEmbedder, queryText, cosine } from "./embed-core.mjs";

const DOCS = "public/diamond-docs.json";
const QVEC = "public/question-vector.json";
const args = process.argv.slice(2);
if (args.length === 0) {
  console.log('사용법: node check-retrieval.mjs "질문" ...  |  --compare "질문"');
  process.exit(1);
}

const { docs } = JSON.parse(readFileSync(DOCS, "utf8"));
const { embed } = await loadEmbedder();

if (args[0] === "--compare") {
  const phrase = args[1];
  if (!phrase) throw new Error('--compare 뒤에 앱에 보낸 질문을 넣으세요.');
  if (!existsSync(QVEC)) throw new Error(`${QVEC}가 없습니다. 브라우저 콘솔의 questionVector를 저장하세요.`);
  const raw = JSON.parse(readFileSync(QVEC, "utf8").replace(/^﻿/, ""));
  const browserVec = Array.isArray(raw) ? raw : Object.values(raw);
  const [nodeVec] = await embed([queryText(phrase)]);
  if (browserVec.length !== nodeVec.length) throw new Error(`차원 불일치: 브라우저 ${browserVec.length}, Node ${nodeVec.length}`);
  const sim = cosine(browserVec.map(Number), nodeVec);
  console.log(`브라우저 ↔ Node 코사인 유사도: ${sim.toFixed(6)} ${sim >= 0.99 ? "(일치)" : "(0.99 미만: ORT 빌드·모델 파일·리비전을 확인하세요)"}`);
  process.exit(0);
}

if (args[0] === "--hybrid") {
  const { hybridSearch, buildBm25Index, tokenize, DEFAULTS } = await import("./src/hybrid.ts");
  let rest = args.slice(1);
  const opts = {};
  const kIdx = rest.indexOf("--vector-k");
  if (kIdx >= 0) {
    const v = rest[kIdx + 1];
    opts.vectorK = v === "all" ? docs.length : Number(v);
    rest = rest.filter((_, i) => i !== kIdx && i !== kIdx + 1);
  }
  const index = buildBm25Index(docs);
  for (const q of rest) {
    const [qv] = await embed([queryText(q)]);
    const out = hybridSearch(qv, q, docs, index, opts);
    console.log(`\n질문: ${q}   (BM25 토큰: ${tokenize(q).join(", ") || "없음"})`);
    console.log(`  벡터 상위 ${opts.vectorK ?? DEFAULTS.vectorK}개 + BM25 최대 ${DEFAULTS.bm25K}개`);
    out.results.forEach((r, i) =>
      console.log(`  ${String(i + 1).padStart(2)}. [${r.method.padEnd(6)}] ${r.chunk.id}  ${r.score.toFixed(4)}  ${r.chunk.section}`),
    );
    const ids = out.results.map((r) => r.chunk.id);
    console.log(`  중복: ${ids.length === new Set(ids).size ? "없음" : "있음!"}  /  벡터 1위 ${out.topVectorScore.toFixed(4)}${out.weak ? "  ⚠ 근거가 약함" : ""}`);
  }
  process.exit(0);
}

for (const q of args) {
  const [qv] = await embed([queryText(q)]);
  const ranked = docs
    .map((d) => ({ id: d.id, section: d.section, score: cosine(qv, d.vector) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 11);
  console.log(`\n질문: ${q}`);
  ranked.forEach((r, i) => {
    const tag = i === 10 ? " (11위)" : "";
    console.log(`  ${String(i + 1).padStart(2)}. ${r.id}  ${r.score.toFixed(4)}  ${r.section}${tag}`);
  });
  if (ranked[0].score < 0.55) console.log("  ⚠ 1위 유사도가 0.55 미만: 근거가 약함");
}
