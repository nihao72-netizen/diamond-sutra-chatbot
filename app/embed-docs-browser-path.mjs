// public/chunks.json의 각 청크에 768차원 vector를 붙여 public/diamond-docs.json으로 저장합니다.
// 사용법: app/에서  node embed-docs-browser-path.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { loadEmbedder, docText, DIM, MODEL_ID, MODEL_REVISION, ONNX_FILE } from "./embed-core.mjs";

const IN = "public/chunks.json";
const OUT = "public/diamond-docs.json";

const chunks = JSON.parse(readFileSync(IN, "utf8"));
const ids = new Set();
for (const c of chunks) {
  for (const k of ["id", "text", "url", "section"]) {
    if (typeof c[k] !== "string" || !c[k].trim()) throw new Error(`${c.id ?? "?"}: ${k} 필드가 비어 있습니다.`);
  }
  if (ids.has(c.id)) throw new Error(`ID 중복: ${c.id}`);
  ids.add(c.id);
  if (c.text.length < 120) console.warn(`  경고: ${c.id} 본문이 ${c.text.length}자입니다(120자 미만).`);
}
console.log(`청크 ${chunks.length}개를 읽었습니다.`);

const { embed } = await loadEmbedder();
const docs = [];
for (const [i, c] of chunks.entries()) {
  const [vector] = await embed([docText(c)]);
  const len = Math.sqrt(vector.reduce((s, x) => s + x * x, 0));
  if (vector.length !== DIM || !vector.every(Number.isFinite) || Math.abs(len - 1) > 1e-3) {
    throw new Error(`${c.id}: 벡터 검증 실패 (길이 ${vector.length}, L2 ${len})`);
  }
  docs.push({ id: c.id, text: c.text, url: c.url, section: c.section, vector });
  console.log(`  [${i + 1}/${chunks.length}] ${c.id} 완료 (L2=${len.toFixed(6)})`);
}

writeFileSync(
  OUT,
  JSON.stringify({ model: MODEL_ID, revision: MODEL_REVISION, onnx: ONNX_FILE, dim: DIM, docs }),
);
console.log(`저장: ${OUT} (${docs.length}개, ${DIM}차원)`);
