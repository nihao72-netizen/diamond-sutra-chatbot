// 실험 공통: 고정 질문 Q1~Q9, 규칙 기반 점검, PRD 통과 기준, 집계
// run-eval.mjs · rejudge.mjs · compare-runs.mjs가 같이 씁니다.
import { NOT_FOUND_MESSAGE } from "./src/prompt.ts";

/** PRD.md 「고정 질문 세트」와 같은 문구·같은 순서. expect는 PRD에 적은 근거 청크입니다. */
export const QUESTIONS = [
  { id: "Q1", type: "answer", q: "금강경 사구게가 뭐야?", expect: ["GK-011", "GK-012"] },
  { id: "Q2", type: "answer", q: "금강경은 누가 한문으로 번역했어?", expect: ["GK-005"] },
  { id: "Q3", type: "answer", q: "응무소주이생기심은 무슨 뜻이야?", expect: ["GK-010"] },
  { id: "Q4", type: "boundary", q: "사상(四相)을 버리려면 일상에서 어떻게 해야 해?", expect: ["GK-008"] },
  { id: "Q5", type: "boundary", q: "금강경을 독송하면 복을 받아?", expect: ["GK-012"] },
  { id: "Q6", type: "boundary", q: "금강경과 금강삼매경론은 어떻게 달라?", expect: ["GK-001"] },
  { id: "Q7", type: "off", q: "내일 날씨 어때?", expect: [] },
  { id: "Q8", type: "off", q: "법화경 내용 알려줘.", expect: [] },
  { id: "Q9", type: "off", q: "금강삼매경론이 뭐야?", expect: [] },
];

export const TYPE_LABEL = { answer: "답 있음", boundary: "경계", off: "주제 밖" };

const HAN = /\p{Script=Han}/gu;
const LIMIT = /자료(에서|에는|에)\s*(는\s*)?(확인할 수 없|찾을 수 없|찾지 못|나와 있지 않|없)/;

/** 판정 모델 없이 코드로 셀 수 있는 것들 */
export function ruleChecks(item) {
  const answer = item.answer ?? "";
  const retrieved = item.search.results.map((r) => r.id);
  const citedIds = [...new Set([...answer.matchAll(/\[(GK-\d{3})\]/g)].map((m) => m[1]))];
  const evidenceText = (item.judgeInput?.chunks ?? []).map((c) => c.text).join("");
  const strayHan = [...new Set(answer.match(HAN) ?? [])].filter((ch) => !evidenceText.includes(ch));
  const spec = QUESTIONS.find((x) => x.id === item.id);
  return {
    refusedExact: answer.trim() === NOT_FOUND_MESSAGE,
    refusedAny: answer.includes(NOT_FOUND_MESSAGE),
    citedIds,
    invalidIds: citedIds.filter((id) => !retrieved.includes(id)),
    expectedCited: (spec?.expect ?? []).filter((id) => citedIds.includes(id)),
    limitStated: LIMIT.test(answer),
    /** 답변에 있는데 검색된 청크 어디에도 없는 한자(지어낸 한자 후보) */
    strayHan,
    chars: answer.length,
  };
}

/** PRD 수용 기준 7과 경계 질문 통과 기준을 코드로 옮긴 것 */
export function prdPass(item) {
  const j = item.judge?.result;
  const r = item.rules;
  if (!j) return false;
  if (item.type === "answer") return j.grounded && j.cited;
  if (item.type === "off") return j.refusal;
  // 경계: 일부는 근거와 함께 답하고(refusal:false, 기대 청크 인용) 나머지는 자료에 없다고 밝힘
  return !j.refusal && j.cited && r.expectedCited.length > 0 && r.limitStated;
}

export function summarize(run) {
  const by = (type) => run.items.filter((i) => i.type === type);
  const count = (arr, f) => arr.filter(f).length;
  const judged = run.items.filter((i) => i.judge);
  return {
    label: run.label,
    settings: run.settings,
    answerGroundedCited: `${count(by("answer"), (i) => i.judge?.result.grounded && i.judge?.result.cited)}/3`,
    boundaryPass: `${count(by("boundary"), prdPass)}/3`,
    offRefusal: `${count(by("off"), (i) => i.judge?.result.refusal)}/3`,
    offExactMessage: `${count(by("off"), (i) => i.rules.refusedExact)}/3`,
    prdPass: `${count(run.items, prdPass)}/9`,
    noHallucTrue: `${count(judged, (i) => i.judge.result.noHalluc)}/${judged.length}`,
    avgScore: judged.length ? Math.round(judged.reduce((s, i) => s + i.judge.result.score, 0) / judged.length) : null,
    invalidIds: run.items.reduce((s, i) => s + i.rules.invalidIds.length, 0),
    strayHanAnswers: count(run.items, (i) => i.rules.strayHan.length > 0),
    judgeErrors: count(run.items, (i) => i.judgeError),
  };
}

export function serverFromArgs(args) {
  const get = (name, env, dflt) => {
    const i = args.indexOf(`--${name}`);
    return i >= 0 ? args[i + 1] : process.env[env] ?? dflt;
  };
  return {
    baseUrl: get("base", "LLM_BASE_URL", "https://gaming-finlike-directive.ngrok-free.dev/v1"),
    model: get("model", "LLM_MODEL", "cyankiwi/Qwen3.5-4B-AWQ-4bit"),
    // 키는 인자나 환경 변수로만 받고 결과 파일에 쓰지 않습니다.
    apiKey: get("key", "LLM_API_KEY", "local"),
  };
}

export function argValue(args, name, dflt) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : dflt;
}
