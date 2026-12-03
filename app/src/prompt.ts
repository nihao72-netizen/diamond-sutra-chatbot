// 답변 프롬프트 조립 (노트북 「근거가 약할 때 프롬프트에 덧붙일 문구」의 실습용 변형)
// v0: 규칙·자료·질문을 user 메시지 하나에 넣음 → [ID] 인용 0개, 중국어 섞임 (docs/experiment-log.md 참고)
// v1: 규칙은 system 메시지로, 자료·질문 뒤에 핵심 규칙을 한 번 더 짧게 붙임
// v2: v1 + 고유명사·경전 구절·한자를 자료 글자 그대로 옮겨 쓰라는 규칙 (7단계 실험: 고유명사 오기·한자 지어냄 대응)
// v3: v1의 규칙 3·4를 고침. 일부만 답할 수 있는 경계 질문을 통째로 거절하지 말고, 답할 부분 + "자료에서 확인할 수 없는 부분"을 밝힘
// v4: v3 + 질문 뒤 재강조 문장에도 "일부만 있으면 답하고 확인할 수 없는 부분을 밝힘"을 넣음
// Node 실험 스크립트(run-eval.mjs)도 이 파일을 쓰므로 config.ts(import.meta.env)를 가져오지 않습니다.
import type { SearchResult } from "./hybrid";
import type { ChatMessage } from "./llm";

export const NOT_FOUND_MESSAGE = "제공된 금강경 자료에서 답을 찾지 못했습니다.";

export type PromptVersion = "v1" | "v2" | "v3" | "v4";
export const PROMPT_VERSION: PromptVersion = "v4"; // 7단계 실험에서 고른 버전 (README 실험 결과 참고)

/** 질문을 받은 시각을 한국 시간으로 */
export function kstNow(date = new Date()): string {
  return new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    dateStyle: "full",
    timeStyle: "short",
  }).format(date);
}

export function buildPrompt(
  question: string,
  results: SearchResult[],
  weak: boolean,
  now = new Date(),
  version: PromptVersion = PROMPT_VERSION,
): ChatMessage[] {
  const system = [
    "당신은 『금강경(금강반야바라밀경)』 안내 챗봇입니다.",
    "사용자 메시지의 [자료]는 한국민족문화대백과사전과 한국어 위키백과의 공개 문서에서 뽑은 조각입니다.",
    "규칙:",
    "1. [자료]에 있는 내용만 답합니다. 자료에 없는 사실, 해석, 예시를 덧붙이지 않습니다.",
    "2. 근거로 쓴 조각의 ID를 문장 끝에 [GK-001]처럼 대괄호로 붙입니다. 모든 문장에 근거 ID가 있어야 합니다.",
    ...(version === "v3" || version === "v4"
      ? [
          `3. 질문에 답할 내용이 [자료]에 전혀 없을 때만 "${NOT_FOUND_MESSAGE}"라고만 답합니다. 금강경이 아닌 다른 경전·문헌·주제만 묻는 질문이 여기에 해당합니다.`,
          "4. 질문의 일부만 [자료]에 있으면 전체를 거절하지 않습니다. 자료에 있는 부분을 근거 ID와 함께 먼저 답하고, 마지막 문장에서 자료로 확인할 수 없는 부분을 \"…은 제공된 자료에서 확인할 수 없습니다.\"라고 구체적으로 밝힙니다. 예: 금강경과 다른 문헌을 비교하라는 질문이면 금강경 부분만 자료로 설명하고, 다른 문헌은 자료에서 확인할 수 없다고 밝힙니다. 자료에 없는 방법·효과를 묻는 질문이면 관련 개념만 자료로 설명하고, 그 방법·효과는 자료에서 확인할 수 없다고 밝힙니다.",
        ]
      : [
          `3. 질문이 금강경에 관한 것이 아니거나 [자료]에서 답을 찾을 수 없으면 "${NOT_FOUND_MESSAGE}"라고만 답합니다.`,
          "4. 질문의 일부만 [자료]에 있으면 그 부분만 답하고, 나머지는 자료에 없다고 밝힙니다.",
        ]),
    "5. 한국어로만 답합니다. 중국어나 영어 문장을 섞지 않습니다. 한자는 자료에 적힌 그대로만 씁니다.",
    `6. 현재 시각은 ${kstNow(now)}(한국 시간)입니다. '지금', '올해', '다음 주' 같은 상대 표현은 이 시각을 기준으로 해석합니다.`,
  ];
  if (version === "v2") {
    system.push(
      "7. 고유명사(경전·분·인물 이름), 경전 구절, 한자는 [자료]에 적힌 글자 그대로 옮겨 씁니다. 자료에 없는 한자나 용어를 새로 만들거나 비슷한 말로 바꾸지 않습니다.",
    );
  }
  if (weak) system.push("주의: 검색된 조각의 유사도가 낮습니다. 짧게 답합니다.");

  const user = [
    "[자료]",
    ...results.map((r) => `[${r.chunk.id} | ${r.chunk.section}] ${r.chunk.text}`),
    "",
    "[질문]",
    question,
    "",
    version === "v2"
      ? `(자료에 있는 내용만, 이름·구절·한자는 자료 글자 그대로, 문장마다 [GK-000] 형식의 근거 ID를 붙여 한국어로 답하세요. 자료에 없으면 "${NOT_FOUND_MESSAGE}")`
      : version === "v4"
        ? `(자료에 있는 내용만, 문장마다 [GK-000] 형식의 근거 ID를 붙여 한국어로 답하세요. 질문의 일부만 자료에 있으면 그 부분을 답하고 마지막 문장에 "…은 제공된 자료에서 확인할 수 없습니다."를 붙이세요. 자료에 전혀 없을 때만 "${NOT_FOUND_MESSAGE}")`
        : `(자료에 있는 내용만, 문장마다 [GK-000] 형식의 근거 ID를 붙여 한국어로 답하세요. 자료에 없으면 "${NOT_FOUND_MESSAGE}")`,
  ];
  return [
    { role: "system", content: system.join("\n") },
    { role: "user", content: user.join("\n") },
  ];
}
