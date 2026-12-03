// Claude(Anthropic) 통신: OpenAI 호환 주소 대신 공식 SDK(@anthropic-ai/sdk)로 Messages API를 부릅니다.
// llm.ts·judge.ts가 주소가 api.anthropic.com일 때만 이 파일을 동적으로 불러옵니다(vLLM·Gemini 사용자는 내려받지 않음).
import Anthropic from "@anthropic-ai/sdk";
import { ApiError, httpMessage, type ChatMessage, type ServerConfig, type StreamHandlers } from "./llm.ts";

/** Claude가 정책상 답을 거절하면 서버가 정한 대체 모델로 한 번 더 시도합니다(지원하지 않는 모델은 그대로 진행). */
const FALLBACK_BETA = "server-side-fallback-2026-07-01";
/** 한 번 답변·판정에 쓰는 최대 출력 토큰. 생각(adaptive thinking) 토큰도 여기에 포함됩니다. */
const MAX_TOKENS = 16000;

function client(cfg: ServerConfig): Anthropic {
  if (!cfg.apiKey.trim()) throw new ApiError("http", "Claude API 키를 넣으세요(console.anthropic.com에서 발급, sk-ant-로 시작).");
  // 브라우저 직접 호출은 SDK가 기본으로 막습니다. 키를 저장하지 않고 사용자 본인 키만 쓰는 수업용 앱이라 켭니다.
  return new Anthropic({ apiKey: cfg.apiKey.trim(), dangerouslyAllowBrowser: true, maxRetries: 1 });
}

/** SDK 오류를 앱의 ApiError로 바꿉니다. 중지(AbortError)는 그대로 던져 화면이 "중지됨"으로 처리하게 합니다. */
function toApiError(e: unknown): unknown {
  if (e instanceof Anthropic.APIUserAbortError) return new DOMException("중지됨", "AbortError");
  if (e instanceof Anthropic.APIConnectionError) return new ApiError("network", "Claude API에 연결하지 못했습니다(네트워크).");
  if (e instanceof Anthropic.APIError && e.status !== undefined) {
    // e.error는 응답 본문 {type, error:{type, message}}입니다. 없으면 SDK 메시지를 씁니다.
    const body = e.error as { error?: { message?: unknown } } | undefined;
    const msg = typeof body?.error?.message === "string" ? body.error.message : e.message;
    const detail = msg ? ` · 서버 메시지: ${msg.slice(0, 200)}` : "";
    const base = e.status === 401 ? "401 인증 오류: Claude API 키를 확인하세요." : httpMessage(e.status, e.headers?.get("retry-after"));
    return new ApiError("http", base + detail, e.status);
  }
  return e;
}

/** OpenAI 형식 메시지에서 system을 떼어 Claude의 system 필드로 옮깁니다. */
function split(messages: ChatMessage[]) {
  const system = messages.filter((m) => m.role === "system").map((m) => m.content).join("\n\n");
  const rest = messages
    .filter((m) => m.role !== "system")
    .map((m) => ({ role: m.role as "user" | "assistant", content: m.content }));
  return { system: system || undefined, messages: rest };
}

export async function listClaudeModels(cfg: ServerConfig, signal?: AbortSignal): Promise<string[]> {
  const c = client(cfg);
  const ids: string[] = [];
  try {
    for await (const m of c.models.list({}, { signal })) ids.push(m.id);
  } catch (e) {
    throw toApiError(e);
  }
  return ids;
}

/** 답변 스트리밍. temperature·chat_template_kwargs는 보내지 않습니다(최신 Claude 모델은 temperature를 400으로 거부). */
export async function streamClaudeChat(
  cfg: ServerConfig,
  messages: ChatMessage[],
  h: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const c = client(cfg);
  let first = true;
  try {
    const stream = c.beta.messages.stream(
      { model: cfg.model, max_tokens: MAX_TOKENS, ...split(messages), betas: [FALLBACK_BETA], fallbacks: "default" },
      { signal },
    );
    stream.on("text", (text) => {
      if (first) {
        first = false;
        h.onFirstByte?.();
      }
      h.onContent(text);
    });
    const msg = await stream.finalMessage();
    if (msg.stop_reason === "refusal") throw new ApiError("stream", "Claude가 정책상 답변을 거절했습니다(stop_reason=refusal).");
    if (msg.stop_reason === "max_tokens") throw new ApiError("stream", `응답이 중단됨: 최대 출력 길이(${MAX_TOKENS} 토큰)에 닿았습니다.`);
  } catch (e) {
    throw toApiError(e);
  }
}

/** 판정 JSON의 모양. 구조화 출력으로 이 모양만 나오게 합니다(값 범위는 judge.ts의 validateJudge가 검사). */
const JUDGE_SCHEMA = {
  type: "object",
  properties: {
    grounded: { type: "boolean" },
    noHalluc: { type: "boolean" },
    cited: { type: "boolean" },
    refusal: { type: "boolean" },
    score: { type: "integer" },
    comment: { type: "string" },
  },
  required: ["grounded", "noHalluc", "cited", "refusal", "score", "comment"],
  additionalProperties: false,
};

/** 판정 요청. 돌려준 raw 문자열은 judge.ts가 JSON.parse·검증합니다. */
export async function judgeClaude(
  cfg: ServerConfig,
  prompt: string,
  signal?: AbortSignal,
): Promise<{ raw: string; finishReason: string }> {
  const c = client(cfg);
  try {
    const msg = await c.beta.messages.create(
      {
        model: cfg.model,
        max_tokens: MAX_TOKENS,
        messages: [{ role: "user", content: prompt }],
        output_config: { format: { type: "json_schema", schema: JUDGE_SCHEMA } },
        betas: [FALLBACK_BETA],
        fallbacks: "default",
      },
      { signal },
    );
    const raw = msg.content.flatMap((b) => (b.type === "text" ? [b.text] : [])).join("");
    // OpenAI 형식의 finish_reason=stop에 해당하는 값은 end_turn입니다.
    return { raw, finishReason: msg.stop_reason === "end_turn" ? "stop" : String(msg.stop_reason) };
  } catch (e) {
    throw toApiError(e);
  }
}
