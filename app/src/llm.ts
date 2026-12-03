// OpenAI 호환 API 통신: 모델 목록 확인, 스트리밍 답변
export type ServerConfig = { baseUrl: string; apiKey: string; model: string };

export type ChatMessage = { role: "system" | "user" | "assistant"; content: string };

export class ApiError extends Error {
  kind: "network" | "http" | "stream" | "timeout";
  status?: number;
  constructor(kind: ApiError["kind"], message: string, status?: number) {
    super(message);
    this.kind = kind;
    this.status = status;
  }
}

export const trimBase = (u: string) => u.trim().replace(/\/+$/, "");

/** 주소가 Anthropic이면 OpenAI 호환 대신 공식 SDK(claude.ts)로 보냅니다. */
export const isClaude = (cfg: ServerConfig) => /^https?:\/\/api\.anthropic\.com(\/|$)/i.test(cfg.baseUrl.trim());

export function headers(cfg: ServerConfig, json = false): Record<string, string> {
  const h: Record<string, string> = { Authorization: `Bearer ${cfg.apiKey || "local"}` };
  // ngrok 무료 터널의 안내 페이지를 건너뜁니다. ngrok 주소에만 붙입니다:
  // Gemini 등 다른 서버는 CORS 사전 요청에서 이 헤더를 허용하지 않아 브라우저가 요청을 막습니다(403).
  if (/ngrok/i.test(cfg.baseUrl)) h["ngrok-skip-browser-warning"] = "1";
  if (json) h["Content-Type"] = "application/json";
  return h;
}

/**
 * chat_template_kwargs(Qwen 생각 모드 끄기)는 vLLM 전용 옵션입니다. Gemini 등은 400으로 거부하므로,
 * 한 번 거부한 서버는 기억해 두고 다음부터 보내지 않습니다.
 */
const rejectsTemplateKwargs = new Set<string>();
export const acceptsTemplateKwargs = (cfg: ServerConfig) => !rejectsTemplateKwargs.has(trimBase(cfg.baseUrl));
export const markRejectsTemplateKwargs = (cfg: ServerConfig) => rejectsTemplateKwargs.add(trimBase(cfg.baseUrl));

/** OpenAI·Gemini 형식의 오류 본문에서 메시지만 꺼냅니다. ({error:{message}} 또는 [{error:{message}}]) */
export function serverMessage(text: string): string {
  try {
    const j = JSON.parse(text);
    const e = (Array.isArray(j) ? j[0] : j)?.error;
    const msg = typeof e === "string" ? e : e?.message;
    if (typeof msg === "string") return msg.slice(0, 200);
  } catch {
    /* JSON이 아니면 메시지를 붙이지 않습니다. */
  }
  return "";
}

/**
 * 채팅(텍스트 답변)에 쓸 수 없는 모델인지 이름으로 거릅니다. Gemini·OpenAI 목록에는 음성(tts)·이미지·임베딩·영상 모델이 섞여 있어
 * 고르면 "response modalities (TEXT) is not supported" 같은 400이 납니다.
 */
export const isChatModel = (id: string) =>
  !/(tts|embed|imagen|image|veo|sora|aqa|native-audio|audio|realtime|transcribe|whisper|dall-e|moderation|lyria|-live|robotics|computer-use)/i.test(id);

/** 텍스트를 못 내는 모델을 골랐을 때의 서버 메시지 */
const NOT_CHAT_MODEL = /response modalit|modalities|does not support (text|chat)|not a chat model|only supports? audio/i;

/** HTTP 상태별 안내 문구 */
export function httpMessage(status: number, retryAfter?: string | null): string {
  if (status === 401) return "401 인증 오류: 인증 서버·프록시의 키를 확인하세요.";
  if (status === 404) return "404: 주소의 /v1 경로와 모델명을 확인하세요(없는 모델은 보통 404).";
  if (status === 429)
    return `429 요청률 제한: 잠시 후 다시 시도하세요${retryAfter ? ` (${retryAfter}초 뒤 권장)` : ""}. 잔액·한도는 서버 설정을 확인하세요.`;
  if (status >= 500) return `${status} 서버 오류: 잠시 후 다시 시도하세요.`;
  return `HTTP ${status} 오류`;
}

/**
 * !res.ok 응답을 ApiError로 바꿉니다.
 * ngrok 터널이 꺼지면 HTML 안내 페이지와 404(ERR_NGROK_3200)가 오는데, 이건 모델명 문제가 아니라 연결 실패로 다룹니다.
 */
export async function httpError(res: Response): Promise<ApiError> {
  let text = "";
  try {
    text = await res.text();
  } catch {
    /* 본문을 못 읽어도 상태 코드로 안내합니다. */
  }
  return errorFromBody(res, text);
}

/** 이미 읽은 오류 본문으로 ApiError를 만듭니다. */
export function errorFromBody(res: Response, text: string): ApiError {
  const ngrok = text.match(/ERR_NGROK_\d+/)?.[0];
  if (ngrok === "ERR_NGROK_3200")
    return new ApiError("network", "ngrok 터널이 꺼져 있습니다(ERR_NGROK_3200). Colab 서버가 켜져 있는지, 주소가 바뀌지 않았는지 확인하세요.", res.status);
  if (ngrok) return new ApiError("network", `ngrok 오류(${ngrok}): 터널 상태와 주소를 확인하세요.`, res.status);
  const detail = serverMessage(text);
  if (NOT_CHAT_MODEL.test(detail))
    return new ApiError(
      "http",
      `이 모델은 텍스트로 답하지 않습니다(음성·이미지 전용 모델). 모델명 칸을 눌러 이름에 tts·image가 없는 모델(예: …-flash)을 고르세요. · 서버 메시지: ${detail}`,
      res.status,
    );
  if (res.status === 404 && /no longer available|not found for api version|is not supported for generatecontent|does not exist/i.test(detail)) {
    const next = suggestedModel(detail);
    return new ApiError(
      "http",
      `404 이 모델은 쓸 수 없습니다(새 사용자에게 막혔거나 없어진 모델). 「연결 확인」을 다시 누르면 응답하는 모델을 찾아 바꿉니다${next ? `(서버 추천: ${next})` : ""}. · 서버 메시지: ${detail}`,
      404,
    );
  }
  if (res.status === 503)
    return new ApiError(
      "http",
      `503 서버 과부하: 이 모델에 요청이 몰려 있습니다(일시적). ${RETRY_DELAYS_MS.length}번 다시 시도했지만 실패했습니다. 잠시 뒤 재시도하거나 모델명을 ★추천 모델로 바꾸세요.${detail ? ` · 서버 메시지: ${detail}` : ""}`,
      503,
    );
  const base = httpMessage(res.status, res.headers.get("retry-after"));
  // Gemini는 잘못된 키에 400("API key not valid")을 돌려주므로 서버 메시지를 같이 보여 줍니다.
  return new ApiError("http", detail ? `${base} · 서버 메시지: ${detail}` : base, res.status);
}

const networkMessage =
  "서버에 연결하지 못했습니다. 주소를 확인하세요. curl로는 되는데 앱에서만 안 되면 CORS 허용과 ngrok 안내 페이지를 확인하세요.";

async function safeFetch(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetchRetrying(url, init);
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("network", networkMessage);
  }
}

/** 503(Gemini "high demand" 등 일시적 과부하)이면 기다렸다가 다시 보냅니다. 기다리는 동안 중지하면 바로 멈춥니다. */
const RETRY_DELAYS_MS = [2000, 5000];
export async function fetchRetrying(url: string, init: RequestInit): Promise<Response> {
  for (let i = 0; ; i++) {
    const res = await fetch(url, init);
    if (res.status !== 503 || i >= RETRY_DELAYS_MS.length) return res;
    await new Promise<void>((resolve, reject) => {
      const t = setTimeout(resolve, RETRY_DELAYS_MS[i]);
      init.signal?.addEventListener("abort", () => {
        clearTimeout(t);
        reject(new DOMException("중지됨", "AbortError"));
      });
    });
  }
}

/**
 * 고른 모델이 실제로 답하는지 짧은 요청("ping")으로 확인합니다. 모델 목록에 있어도
 * 새 사용자에게 막힌 모델(Gemini 404 "no longer available to new users")이나 채팅을 못 하는 모델이 있기 때문입니다.
 * 토큰 상한은 보내지 않습니다(OpenAI 추론 모델은 max_tokens를 400으로 거부). 답이 짧아 비용은 거의 없습니다.
 */
export async function probeModel(cfg: ServerConfig, signal?: AbortSignal): Promise<void> {
  const res = await safeFetch(`${trimBase(cfg.baseUrl)}/chat/completions`, {
    method: "POST",
    headers: headers(cfg, true),
    body: JSON.stringify({ model: cfg.model, messages: [{ role: "user", content: "ping" }], stream: false }),
    signal,
  });
  if (!res.ok) throw await httpError(res);
}

/** 서버 오류 메시지가 권하는 다른 모델(예: "use models/gemini-3.5-flash-lite")을 꺼냅니다. */
export function suggestedModel(message: string): string | undefined {
  return message.match(/use (?:models\/)?([a-z0-9][\w.-]*[a-z0-9])/i)?.[1];
}

/** 이 모델을 쓸 수 없어서 난 오류인지(다른 모델로 바꾸면 해결되는지) */
export const isModelUnavailable = (e: unknown) => e instanceof ApiError && (e.status === 404 || e.status === 400);

/** GET {base}/models → data[].id 목록 */
export async function listModels(cfg: ServerConfig, signal?: AbortSignal): Promise<string[]> {
  if (isClaude(cfg)) return (await import("./claude.ts")).listClaudeModels(cfg, signal);
  const res = await safeFetch(`${trimBase(cfg.baseUrl)}/models`, { headers: headers(cfg), signal });
  if (!res.ok) throw await httpError(res);
  const text = await res.text();
  let body: { data?: { id: string }[] };
  try {
    body = JSON.parse(text);
  } catch {
    throw new ApiError("http", "JSON이 아닌 응답을 받았습니다. ngrok 안내 페이지이거나 주소가 틀렸을 수 있습니다.");
  }
  // Gemini는 "models/gemini-…"처럼 접두사를 붙여 돌려주지만 요청에는 접두사 없이 씁니다.
  return (body.data ?? []).map((m) => m.id.replace(/^models\//, ""));
}

export type StreamHandlers = {
  onContent: (text: string) => void; // 답변 조각
  onReasoning?: (text: string) => void; // 생각 모드의 생각 조각
  onFirstByte?: () => void;
};

export type StreamOptions = {
  disableThinking: boolean;
  /** 정하지 않으면 서버 기본값을 씁니다. */
  temperature?: number;
  signal: AbortSignal;
};

/**
 * POST {base}/chat/completions (stream: true)
 * 정상 종료([DONE])면 resolve, 중지하면 AbortError, [DONE] 없이 끊기면 ApiError("stream")를 던집니다.
 */
export async function streamChat(
  cfg: ServerConfig,
  messages: ChatMessage[],
  h: StreamHandlers,
  opts: StreamOptions,
): Promise<void> {
  if (isClaude(cfg)) return (await import("./claude.ts")).streamClaudeChat(cfg, messages, h, opts.signal);
  const body: Record<string, unknown> = { model: cfg.model, messages, stream: true };
  if (opts.disableThinking && acceptsTemplateKwargs(cfg)) body.chat_template_kwargs = { enable_thinking: false };
  if (opts.temperature !== undefined) body.temperature = opts.temperature;

  const send = () =>
    safeFetch(`${trimBase(cfg.baseUrl)}/chat/completions`, {
      method: "POST",
      headers: headers(cfg, true),
      body: JSON.stringify(body),
      signal: opts.signal,
    });
  let res = await send();
  // 400이면 거부된 선택 옵션을 빼고 다시 보냅니다(옵션마다 한 번씩).
  // chat_template_kwargs: vLLM 전용이라 Gemini·OpenAI가 거부 / temperature: OpenAI 추론 모델 일부가 거부
  while (res.status === 400 && (body.chat_template_kwargs || body.temperature !== undefined)) {
    const text = await res.text();
    if (body.chat_template_kwargs && /chat_template_kwargs|unknown name|unrecognized|extra (inputs|fields)/i.test(text)) {
      markRejectsTemplateKwargs(cfg);
      delete body.chat_template_kwargs;
    } else if (body.temperature !== undefined && /temperature/i.test(text)) {
      delete body.temperature;
    } else {
      throw errorFromBody(res, text);
    }
    res = await send();
  }
  if (!res.ok) throw await httpError(res);
  if (!res.body) throw new ApiError("stream", "응답 본문이 없습니다.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let first = true;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (first) {
      first = false;
      h.onFirstByte?.();
    }
    buffer += decoder.decode(value, { stream: true });
    // 완성된 줄만 처리하고, 마지막 미완성 조각은 다음 읽기와 합칩니다.
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const raw of lines) {
      const line = raw.trim();
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") return;
      let frame: {
        error?: { message?: string } | string;
        choices?: { delta?: { content?: unknown; reasoning?: unknown; reasoning_content?: unknown } }[];
      };
      try {
        frame = JSON.parse(payload);
      } catch {
        continue;
      }
      if (frame.error) {
        const msg = typeof frame.error === "string" ? frame.error : frame.error.message;
        throw new ApiError("stream", `서버가 오류를 보냈습니다: ${msg ?? "알 수 없는 오류"}`);
      }
      const delta = frame.choices?.[0]?.delta;
      if (typeof delta?.content === "string" && delta.content) h.onContent(delta.content);
      const reasoning = delta?.reasoning ?? delta?.reasoning_content;
      if (typeof reasoning === "string" && reasoning) h.onReasoning?.(reasoning);
    }
  }
  throw new ApiError("stream", "응답이 중단됨: [DONE] 신호 없이 연결이 끝났습니다.");
}
