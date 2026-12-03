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

export const APP_NAME = "금강경 안내 챗봇";

// 7단계 실험에서 고른 설정 (README 「실험 결과」 참고)
/** 답변 temperature. 서버 기본값일 때 중국어·힌디어 섞임, 지어낸 한자가 나와 0으로 고정했습니다. */
export const ANSWER_TEMPERATURE = 0;
/** BM25에서 뺄 말. "금강경"은 15개 청크 모두에 있어 BM25가 관련 없는 청크를 더하는 원인이었습니다. */
export const BM25_EXTRA_STOPWORDS = ["금강경"];
