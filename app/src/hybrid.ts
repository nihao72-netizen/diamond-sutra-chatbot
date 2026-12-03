// 하이브리드 검색: 벡터(코사인) 상위 K개 + 겹치지 않는 BM25 후보 최대 M개
// 브라우저 앱과 Node 점검 스크립트(check-retrieval.mjs --hybrid)가 같은 코드를 씁니다.

export type Chunk = {
  id: string;
  text: string;
  url: string;
  section: string;
  vector: number[];
};

export type Method = "vector" | "bm25";

export type SearchResult = {
  chunk: Chunk;
  /** vector: 코사인 유사도 / bm25: 추가된 BM25 후보 중 최고점으로 나눈 값(0~1). 서로 기준이 달라 직접 비교하지 않습니다. */
  score: number;
  method: Method;
};

export type SearchOptions = {
  vectorK?: number; // 벡터 상위 몇 개를 고를지 (기본 10)
  bm25K?: number; // BM25 후보를 최대 몇 개 더할지 (기본 5)
  weakThreshold?: number; // 벡터 1위가 이 값보다 낮으면 근거가 약함 (기본 0.55)
};

export type SearchOutput = {
  results: SearchResult[];
  topVectorScore: number;
  weak: boolean;
};

export const DEFAULTS = { vectorK: 10, bm25K: 5, weakThreshold: 0.55 };

// ---------- 벡터 검색 ----------

/** 두 벡터가 모두 길이 1이면 내적 = 코사인 유사도 */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// ---------- BM25 ----------

// 질문에 흔히 붙는 말. 검색어로 쓰지 않습니다.
const STOPWORDS = new Set([
  "뭐야", "무엇", "무엇인가", "무엇이야", "뭔가", "뭔지", "알려줘", "알려", "주세요", "설명", "설명해",
  "설명해줘", "어떻게", "어떤", "어때", "어떠", "무슨", "누가", "누구", "언제", "어디", "어디서", "왜",
  "있어", "있나", "있는", "없어", "해야", "하는", "하면", "하나", "그리고", "그러나", "그래서", "또는",
  "이것", "그것", "저것", "대해", "대한", "관해", "관한", "정도", "다른", "달라", "다르", "같은", "같이",
  "받아", "의미", "이야", "인가", "인지", "이다", "입니다", "있다", "한다", "했다", "되었다", "것이다",
]);

// 길이가 긴 것부터 떼어 냅니다. 떼고 남은 말이 2글자 이상일 때만 뗍니다.
const JOSA = [
  "에서는", "으로는", "이라고", "이라는", "에서", "으로", "에게", "께서", "부터", "까지", "처럼", "보다",
  "이란", "라는", "라고", "이며", "이고", "와는", "과는", "이나", "이야", "인가", "에는", "로는",
  "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "나", "야",
];

function stripJosa(token: string): string {
  for (const j of JOSA) {
    if (token.length - j.length >= 2 && token.endsWith(j)) return token.slice(0, -j.length);
  }
  return token;
}

/** 한글·한자·영문·숫자 덩어리로 자르고, 조사를 떼고, 한 글자 토큰과 불용어를 뺍니다. extra는 실험용 추가 불용어입니다. */
export function tokenize(text: string, extra: ReadonlySet<string> = new Set()): string[] {
  const raw = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  const out: string[] = [];
  for (const r of raw) {
    const t = stripJosa(r);
    if (t.length < 2 || STOPWORDS.has(t) || STOPWORDS.has(r) || extra.has(t)) continue;
    out.push(t);
  }
  return out;
}

export type Bm25Index = { docTokens: string[][]; avgLen: number; extraStopwords: ReadonlySet<string> };

/** extraStopwords: 거의 모든 청크에 있어 변별력이 없는 말(예: "금강경")을 BM25에서 뺄 때 씁니다. 기본은 없음. */
export function buildBm25Index(chunks: Chunk[], extraStopwords: string[] = []): Bm25Index {
  const extra = new Set(extraStopwords.map((w) => w.toLowerCase()));
  // 청크 ID는 검색하지 않고 본문(text)만 씁니다.
  const docTokens = chunks.map((c) => tokenize(c.text, extra));
  const avgLen = docTokens.reduce((s, d) => s + d.length, 0) / Math.max(docTokens.length, 1);
  return { docTokens, avgLen, extraStopwords: extra };
}

/** 질문 토큰이 본문 토큰의 일부와 일치해도(본문 토큰이 질문 토큰을 포함해도) 셉니다. */
export function bm25Scores(query: string, index: Bm25Index, k1 = 1.2, b = 0.75): number[] {
  const qTokens = [...new Set(tokenize(query, index.extraStopwords))];
  const N = index.docTokens.length;
  const scores = new Array<number>(N).fill(0);
  for (const q of qTokens) {
    const tfs = index.docTokens.map((toks) => toks.filter((t) => t.includes(q)).length);
    const df = tfs.filter((tf) => tf > 0).length;
    if (df === 0) continue;
    const idf = Math.log((N - df + 0.5) / (df + 0.5) + 1);
    tfs.forEach((tf, i) => {
      if (tf === 0) return;
      const len = index.docTokens[i].length;
      scores[i] += (idf * (tf * (k1 + 1))) / (tf + k1 * (1 - b + (b * len) / index.avgLen));
    });
  }
  return scores;
}

// ---------- 하이브리드 ----------

export function hybridSearch(
  queryVector: ArrayLike<number>,
  query: string,
  chunks: Chunk[],
  index: Bm25Index,
  options: SearchOptions = {},
): SearchOutput {
  const { vectorK, bm25K, weakThreshold } = { ...DEFAULTS, ...options };

  const byVector = chunks
    .map((chunk) => ({ chunk, score: cosine(queryVector, chunk.vector) }))
    .sort((a, b) => b.score - a.score);
  const vectorTop = byVector.slice(0, vectorK);
  const topVectorScore = byVector[0]?.score ?? 0;
  const picked = new Set(vectorTop.map((r) => r.chunk.id));

  const bm = bm25Scores(query, index);
  const bmCandidates = chunks
    .map((chunk, i) => ({ chunk, raw: bm[i] }))
    .filter((r) => r.raw > 0 && !picked.has(r.chunk.id))
    .sort((a, b) => b.raw - a.raw)
    .slice(0, bm25K);
  const maxRaw = Math.max(...bmCandidates.map((r) => r.raw), 0);

  const results: SearchResult[] = [
    ...vectorTop.map((r) => ({ chunk: r.chunk, score: r.score, method: "vector" as const })),
    ...bmCandidates.map((r) => ({ chunk: r.chunk, score: maxRaw ? r.raw / maxRaw : 0, method: "bm25" as const })),
  ];
  return { results, topVectorScore, weak: topVectorScore < weakThreshold };
}
