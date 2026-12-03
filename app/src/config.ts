// 임베딩 설정: Node 스크립트(embed-core.mjs)와 반드시 같아야 벡터를 비교할 수 있습니다.
export const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
export const MODEL_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66";
export const ONNX_FILE = "model_no_gather_q4.onnx";
export const ONNX_DATA_FILE = "model_no_gather_q4.onnx_data";
export const DIM = 768;

export const queryText = (q: string) => `task: search result | query: ${q}`;

export const DOCS_URL = `${import.meta.env.BASE_URL}diamond-docs.json`;

// API 서버 기본값 (주소·모델명만 localStorage에 저장하고 키는 저장하지 않습니다)
export const DEFAULT_BASE_URL = "https://gaming-finlike-directive.ngrok-free.dev/v1";
export const DEFAULT_MODEL = "cyankiwi/Qwen3.5-4B-AWQ-4bit";

/**
 * 「API 서버 연결」의 서버 종류. 고르면 주소·모델명을 채우고 키 안내를 바꿉니다(키는 어느 경우에도 저장하지 않음).
 * 모델명이 빈 칸인 서버는 모델이 자주 바뀌므로 「연결 확인」으로 받은 목록에서 고릅니다.
 */
export type PresetId = "vllm" | "openai" | "claude" | "gemini";
export type Preset = {
  id: PresetId;
  label: string;
  baseUrl: string;
  model: string;
  keyLabel: string;
  keyPlaceholder: string;
  /** Qwen 생각 모드 끄기(chat_template_kwargs)를 보여 줄지. vLLM에서만 뜻이 있습니다. */
  thinkingToggle: boolean;
  help: string[];
};

export const PRESETS: Preset[] = [
  {
    id: "vllm",
    label: "1. vLLM (Colab)",
    baseUrl: DEFAULT_BASE_URL,
    model: DEFAULT_MODEL,
    keyLabel: "키: 아무 값",
    keyPlaceholder: "비워 두면 local",
    thinkingToggle: true,
    help: [
      "주소: Colab에서 vLLM을 켠 뒤 ngrok이 알려 준 https 주소 끝에 /v1을 붙입니다. 기본값은 강사 서버이고, Colab을 다시 켜면 주소가 바뀝니다.",
      "키: vLLM을 --api-key 없이 켰다면 아무 값이나 됩니다.",
      "모델명: vLLM을 켤 때 준 모델 이름입니다(강사 서버: cyankiwi/Qwen3.5-4B-AWQ-4bit).",
    ],
  },
  {
    id: "openai",
    label: "2. OpenAI (Codex)",
    baseUrl: "https://api.openai.com/v1",
    model: "",
    keyLabel: "OpenAI API 키 (sk-…)",
    keyPlaceholder: "sk-…",
    thinkingToggle: false,
    help: [
      "주소: https://api.openai.com/v1 (바꾸지 않습니다).",
      "키: platform.openai.com → API keys에서 만듭니다. ChatGPT·Codex 구독과 API 요금은 따로라서 API 결제 등록이 필요합니다.",
      "모델명: 「연결 확인」을 누르면 채팅 모델만 목록(선택 상자)으로 나오고, 고른 모델에 짧은 시험 요청을 보내 실제로 답하는지 확인합니다. 답하지 않으면 다른 모델로 바꿉니다.",
    ],
  },
  {
    id: "claude",
    label: "3. Claude (Anthropic)",
    baseUrl: "https://api.anthropic.com",
    model: "claude-opus-5-5",
    keyLabel: "Claude API 키 (sk-ant-…)",
    keyPlaceholder: "sk-ant-…",
    thinkingToggle: false,
    help: [
      "주소: https://api.anthropic.com (바꾸지 않습니다). 이 주소면 앱이 OpenAI 호환 대신 Anthropic 공식 SDK로 보냅니다.",
      "키: console.anthropic.com → API Keys에서 만듭니다. Claude.ai 구독과 API 요금은 따로라서 크레딧 충전이 필요합니다.",
      "모델명: 기본값 claude-opus-5-5. 「연결 확인」으로 쓸 수 있는 모델 목록을 볼 수 있습니다. temperature는 보내지 않습니다(최신 Claude 모델은 받지 않음).",
    ],
  },
  {
    id: "gemini",
    label: "4. Gemini (Google AI Studio)",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    model: "",
    keyLabel: "Gemini API 키 (AIza…)",
    keyPlaceholder: "AIza…",
    thinkingToggle: false,
    help: [
      "주소: https://generativelanguage.googleapis.com/v1beta/openai (Gemini의 OpenAI 호환 주소, 바꾸지 않습니다).",
      "키: aistudio.google.com → Get API key에서 만듭니다. 무료 등급은 분당 요청 수 제한이 있어 429가 나면 잠시 뒤 다시 시도합니다.",
      "모델명: 「연결 확인」을 누르면 글로 답하는 모델만 목록(선택 상자)으로 나오고, 고른 모델에 짧은 시험 요청(ping)을 보내 실제로 답하는지 확인합니다. 새 사용자에게 막힌 모델(404)이면 답하는 모델로 바꿔 줍니다.",
    ],
  },
];

/** 버전 숫자("3.5" → [3,5])를 비교합니다. */
function newerFirst(a: string, b: string): number {
  const va = (a.match(/\d+(\.\d+)*/)?.[0] ?? "0").split(".").map(Number);
  const vb = (b.match(/\d+(\.\d+)*/)?.[0] ?? "0").split(".").map(Number);
  for (let i = 0; i < Math.max(va.length, vb.length); i++) if ((vb[i] ?? 0) !== (va[i] ?? 0)) return (vb[i] ?? 0) - (va[i] ?? 0);
  return 0;
}

/**
 * 「연결 확인」으로 받은 채팅 모델 목록에서 추천 모델을 고릅니다(없으면 undefined).
 * Gemini: 정식판 gemini-N-flash 중 최신(preview·lite·gemma 제외. gemma는 Gemini API에서 system 지시를 못 받을 수 있음)
 * OpenAI: gpt-N-mini 중 최신 / 그 밖: 프리셋 기본 모델
 */
export function recommendModel(preset: Preset, usable: string[]): string | undefined {
  if (preset.model && usable.includes(preset.model)) return preset.model;
  const pick = (re: RegExp) => usable.filter((m) => re.test(m)).sort(newerFirst)[0];
  if (preset.id === "gemini") return pick(/^gemini-\d+(\.\d+)?-flash$/) ?? (usable.includes("gemini-flash-latest") ? "gemini-flash-latest" : undefined);
  if (preset.id === "openai") return pick(/^gpt-\d+(\.\d+)?-mini$/) ?? pick(/^gpt-\d+(\.\d+)?$/);
  return undefined;
}

/** 저장된 주소로 서버 종류를 짐작합니다(프리셋을 처음 도입하기 전 저장값 호환). */
export function guessPreset(baseUrl: string): PresetId {
  if (/api\.openai\.com/i.test(baseUrl)) return "openai";
  if (/api\.anthropic\.com/i.test(baseUrl)) return "claude";
  if (/generativelanguage\.googleapis\.com/i.test(baseUrl)) return "gemini";
  return "vllm";
}

export const APP_NAME = "금강경 안내 챗봇";

// 7단계 실험에서 고른 설정 (README 「실험 결과」 참고)
/** 답변 temperature. 서버 기본값일 때 중국어·힌디어 섞임, 지어낸 한자가 나와 0으로 고정했습니다. */
export const ANSWER_TEMPERATURE = 0;
/** BM25에서 뺄 말. "금강경"은 15개 청크 모두에 있어 BM25가 관련 없는 청크를 더하는 원인이었습니다. */
export const BM25_EXTRA_STOPWORDS = ["금강경"];
