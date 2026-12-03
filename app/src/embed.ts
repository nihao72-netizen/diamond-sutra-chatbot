// 브라우저 임베딩: Transformers.js 토크나이저 + ONNX Runtime Web(WASM) 세션
// Node(embed-core.mjs)와 같은 모델 파일·리비전·접두어·mean pooling·L2 정규화를 씁니다.
import { AutoTokenizer, env as hfEnv } from "@huggingface/transformers";
import * as ort from "onnxruntime-web";
import { DIM, MODEL_ID, MODEL_REVISION, ONNX_DATA_FILE, ONNX_FILE, queryText } from "./config";

export type LoadProgress = {
  file: string;
  loaded: number;
  total: number;
  cached: boolean;
  done: boolean;
};

const CACHE_NAME = `diamond-embed-${MODEL_REVISION.slice(0, 7)}`;
const fileUrl = (name: string) => `https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}/onnx/${name}`;

hfEnv.allowLocalModels = false; // 같은 사이트의 /models/ 경로를 찾지 않게 합니다.
ort.env.wasm.numThreads = 1; // GitHub Pages는 교차 출처 격리를 켤 수 없어 단일 스레드로 실행합니다.
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions?.web ?? "1.31.1"}/dist/`;

async function openCache(): Promise<Cache | null> {
  try {
    return "caches" in self ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null; // 캐시를 못 열어도 다운로드한 파일로 계속 진행합니다.
  }
}

/** 캐시에 있으면 캐시에서, 없으면 내려받으며 진행률을 알리고 캐시에 저장을 시도합니다. */
async function fetchFile(name: string, onProgress: (p: LoadProgress) => void): Promise<Uint8Array> {
  const url = fileUrl(name);
  const cache = await openCache();
  try {
    const hit = await cache?.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onProgress({ file: name, loaded: buf.length, total: buf.length, cached: true, done: true });
      return buf;
    }
  } catch {
    /* 캐시 읽기 실패 → 내려받기 */
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`${name} 다운로드 실패: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body?.getReader();
  let bytes: Uint8Array;
  if (!reader) {
    bytes = new Uint8Array(await res.arrayBuffer());
  } else {
    const parts: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      loaded += value.length;
      onProgress({ file: name, loaded, total, cached: false, done: false });
    }
    bytes = new Uint8Array(loaded);
    let off = 0;
    for (const p of parts) {
      bytes.set(p, off);
      off += p.length;
    }
  }
  onProgress({ file: name, loaded: bytes.length, total: total || bytes.length, cached: false, done: true });

  // 본문 스트림과 Content-Length가 있었을 때만 저장하고, 실패하면 한 번 더 시도합니다.
  if (cache && reader && total) {
    const put = () =>
      cache.put(url, new Response(bytes.slice().buffer, { headers: { "Content-Type": "application/octet-stream" } }));
    try {
      await put();
    } catch {
      try {
        await put();
      } catch {
        /* 저장 실패해도 이번 질문은 처리합니다. */
      }
    }
  }
  return bytes;
}

type Embedder = { embedQuery: (q: string) => Promise<number[]> };
let embedderPromise: Promise<Embedder> | null = null;

export function getEmbedder(onProgress: (p: LoadProgress) => void): Promise<Embedder> {
  if (!embedderPromise) {
    embedderPromise = createEmbedder(onProgress).catch((e) => {
      embedderPromise = null; // 실패하면 다음 질문에서 다시 시도합니다.
      throw e;
    });
  }
  return embedderPromise;
}

async function createEmbedder(onProgress: (p: LoadProgress) => void): Promise<Embedder> {
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { revision: MODEL_REVISION });
  const core = await fetchFile(ONNX_FILE, onProgress);
  const data = await fetchFile(ONNX_DATA_FILE, onProgress);
  const session = await ort.InferenceSession.create(core, {
    executionProviders: ["wasm"],
    externalData: [{ path: ONNX_DATA_FILE, data }],
  });

  async function embedQuery(q: string): Promise<number[]> {
    const enc = tokenizer([queryText(q)], { padding: true, truncation: true, max_length: 2048 });
    const [batch, seq] = enc.input_ids.dims as number[];
    const ids = enc.input_ids.data as BigInt64Array;
    const mask = enc.attention_mask.data as BigInt64Array;
    const out = await session.run({
      input_ids: new ort.Tensor("int64", ids, [batch, seq]),
      attention_mask: new ort.Tensor("int64", mask, [batch, seq]),
    });
    const hidden = out.last_hidden_state;
    if (!hidden || hidden.dims[2] !== DIM) throw new Error("임베딩 출력 형태가 예상과 다릅니다.");
    const h = hidden.data as Float32Array;
    const v = new Float64Array(DIM);
    let count = 0;
    for (let t = 0; t < seq; t++) {
      if (Number(mask[t]) === 0) continue; // 패딩 토큰 제외
      count++;
      for (let d = 0; d < DIM; d++) v[d] += h[t * DIM + d];
    }
    let norm = 0;
    for (let d = 0; d < DIM; d++) {
      v[d] /= count;
      norm += v[d] * v[d];
    }
    norm = Math.sqrt(norm);
    return Array.from(v, (x) => x / norm);
  }
  return { embedQuery };
}
