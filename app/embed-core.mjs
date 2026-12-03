// Node용 임베딩 공통 모듈 (embed-docs-browser-path.mjs, check-retrieval.mjs에서 사용)
// 브라우저(src/embed.ts)와 같은 모델 파일·리비전·접두어·풀링을 써야 벡터를 비교할 수 있습니다.
import { AutoTokenizer, env } from "@huggingface/transformers";
import * as ort from "onnxruntime-node";
import { existsSync, mkdirSync, createWriteStream, statSync } from "node:fs";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
// 모델 저장소의 커밋을 고정해 브라우저와 Node가 같은 파일을 받게 합니다.
export const MODEL_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66";
export const ONNX_FILE = "model_no_gather_q4.onnx";
export const ONNX_DATA_FILE = "model_no_gather_q4.onnx_data";
export const DIM = 768;

// 모델 카드의 검색용 접두어
export const queryText = (q) => `task: search result | query: ${q}`;
export const docText = (chunk) => `title: ${chunk.section || "none"} | text: ${chunk.text}`;

const here = path.dirname(fileURLToPath(import.meta.url));
const cacheDir = path.join(here, ".model-cache", MODEL_REVISION);

const fileUrl = (name) =>
  `https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}/onnx/${name}`;

async function download(name) {
  const dest = path.join(cacheDir, name);
  if (existsSync(dest) && statSync(dest).size > 0) {
    console.log(`  캐시 사용: ${name}`);
    return dest;
  }
  mkdirSync(cacheDir, { recursive: true });
  const res = await fetch(fileUrl(name));
  if (!res.ok || !res.body) throw new Error(`${name} 다운로드 실패: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  let done = 0;
  let lastPct = -10;
  const body = Readable.fromWeb(res.body);
  body.on("data", (c) => {
    done += c.length;
    const pct = total ? Math.floor((done / total) * 100) : 0;
    if (pct >= lastPct + 10) {
      lastPct = pct;
      console.log(`  ${name}: ${pct}% (${(done / 1e6).toFixed(1)}MB)`);
    }
  });
  const tmp = dest + ".part";
  await pipeline(body, createWriteStream(tmp));
  const { renameSync } = await import("node:fs");
  renameSync(tmp, dest);
  return dest;
}

export async function loadEmbedder() {
  console.log("임베딩 모델 준비 중...");
  env.allowLocalModels = false;
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { revision: MODEL_REVISION });
  const onnxPath = await download(ONNX_FILE);
  await download(ONNX_DATA_FILE); // 같은 폴더에 두면 ORT가 외부 가중치를 찾습니다.
  const session = await ort.InferenceSession.create(onnxPath, { executionProviders: ["cpu"] });
  console.log(`  입력: ${session.inputNames.join(", ")} / 출력: ${session.outputNames.join(", ")}`);

  // texts: 접두어까지 붙인 문자열 배열 → 길이 1로 정규화된 768차원 벡터 배열
  async function embed(texts) {
    const enc = tokenizer(texts, { padding: true, truncation: true, max_length: 2048 });
    const [batch, seq] = enc.input_ids.dims;
    const feeds = {};
    for (const name of session.inputNames) {
      if (name === "input_ids") feeds[name] = new ort.Tensor("int64", enc.input_ids.data, [batch, seq]);
      else if (name === "attention_mask")
        feeds[name] = new ort.Tensor("int64", enc.attention_mask.data, [batch, seq]);
      else throw new Error(`예상하지 못한 모델 입력: ${name}`);
    }
    const out = await session.run(feeds);
    const hidden = out.last_hidden_state;
    if (!hidden) throw new Error("last_hidden_state 출력이 없습니다.");
    const hiddenDim = hidden.dims[2];
    if (hiddenDim !== DIM) throw new Error(`차원이 ${hiddenDim}입니다(기대값 ${DIM}).`);
    const h = hidden.data;
    const mask = enc.attention_mask.data;
    const vectors = [];
    for (let b = 0; b < batch; b++) {
      const v = new Float64Array(DIM);
      let count = 0;
      for (let t = 0; t < seq; t++) {
        if (Number(mask[b * seq + t]) === 0) continue; // 패딩 토큰 제외
        count++;
        const base = (b * seq + t) * DIM;
        for (let d = 0; d < DIM; d++) v[d] += h[base + d];
      }
      let norm = 0;
      for (let d = 0; d < DIM; d++) {
        v[d] /= count;
        norm += v[d] * v[d];
      }
      norm = Math.sqrt(norm);
      vectors.push(Array.from(v, (x) => x / norm));
    }
    return vectors;
  }
  return { embed };
}

// 두 벡터 모두 길이 1이면 내적 = 코사인 유사도
export const cosine = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
