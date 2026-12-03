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

export function headers(cfg: ServerConfig, json = false): Record<string, string> {
  const h: Record<string, string> = {
    Authorization: `Bearer ${cfg.apiKey || "local"}`,
    "ngrok-skip-browser-warning": "1", // ngrok 무료 터널의 안내 페이지를 건너뜁니다.
  };
  if (json) h["Content-Type"] = "application/json";
  return h;
}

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
  const ngrok = text.match(/ERR_NGROK_\d+/)?.[0];
  if (ngrok === "ERR_NGROK_3200")
    return new ApiError("network", "ngrok 터널이 꺼져 있습니다(ERR_NGROK_3200). Colab 서버가 켜져 있는지, 주소가 바뀌지 않았는지 확인하세요.", res.status);
  if (ngrok) return new ApiError("network", `ngrok 오류(${ngrok}): 터널 상태와 주소를 확인하세요.`, res.status);
  return new ApiError("http", httpMessage(res.status, res.headers.get("retry-after")), res.status);
}

const networkMessage =
  "서버에 연결하지 못했습니다. 주소를 확인하세요. curl로는 되는데 앱에서만 안 되면 CORS 허용과 ngrok 안내 페이지를 확인하세요.";

async function safeFetch(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("network", networkMessage);
  }
}

/** GET {base}/models → data[].id 목록 */
export async function listModels(cfg: ServerConfig, signal?: AbortSignal): Promise<string[]> {
  const res = await safeFetch(`${trimBase(cfg.baseUrl)}/models`, { headers: headers(cfg), signal });
  if (!res.ok) throw await httpError(res);
  const text = await res.text();
  let body: { data?: { id: string }[] };
  try {
    body = JSON.parse(text);
  } catch {
    throw new ApiError("http", "JSON이 아닌 응답을 받았습니다. ngrok 안내 페이지이거나 주소가 틀렸을 수 있습니다.");
  }
  return (body.data ?? []).map((m) => m.id);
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
  const body: Record<string, unknown> = { model: cfg.model, messages, stream: true };
  if (opts.disableThinking) body.chat_template_kwargs = { enable_thinking: false };
  if (opts.temperature !== undefined) body.temperature = opts.temperature;

  const res = await safeFetch(`${trimBase(cfg.baseUrl)}/chat/completions`, {
    method: "POST",
    headers: headers(cfg, true),
    body: JSON.stringify(body),
    signal: opts.signal,
  });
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
