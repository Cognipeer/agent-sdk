/** `name` of the system message that tells the model it is repeating itself. */
export const REPEAT_NOTICE_NAME = "repeated_tool_call";

const asText = (value: unknown): string => {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value) ?? "";
  } catch {
    return String(value);
  }
};

/**
 * A result without what differs between two runs of the same command although
 * nothing changed: date-times, measured durations and raw clock differences
 * (`11.995267152786255`). Whole seconds and short decimals stay, because they
 * can be the progress a poll is waiting for.
 */
const withoutTimings = (text: string): string =>
  text
    .replace(/\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}([.,]\d+)?)?(Z|[+-]\d{2}:?\d{2})?/g, "<time>")
    .replace(/\b\d+(\.\d+)?\s?(ns|µs|us|ms)\b/g, "<time>")
    .replace(/\b\d+\.\d+\s?(s|sec|secs|seconds?)\b/g, "<time>")
    .replace(/\b\d+\.\d{6,}(e[+-]?\d+)?\b/gi, "<time>");

const callsOf = (message: any): any[] => (Array.isArray(message?.tool_calls) ? message.tool_calls : []);
const nameOf = (call: any): string => call?.function?.name ?? call?.name ?? "";
const requestOf = (calls: any[]): string =>
  JSON.stringify(calls.map((call) => [nameOf(call), asText(call?.function?.arguments ?? call?.args ?? "")]));

/**
 * How many tool rounds in a row, counted from the end of the transcript, made
 * exactly the same calls and got the same results, measured times aside.
 *
 * Results are compared as the tool returned them (`toolHistory`) when known:
 * the message text can carry a per-call id. A changed result ends the count, so
 * polling something that moves is not a repeat; neither is a call made again
 * after something else was done, or after the user spoke.
 */
export function countRepeatedToolRounds(
  messages: readonly any[],
  toolHistory?: readonly any[],
): { count: number; toolNames: string[] } {
  const resultText = (results: Map<string, any>, call: any): string => {
    const id = call?.id;
    if (id && Array.isArray(toolHistory)) {
      for (let index = toolHistory.length - 1; index >= 0; index -= 1) {
        const entry = toolHistory[index];
        if (entry?.tool_call_id === id) return asText(entry.rawOutput ?? entry.output);
      }
    }
    return asText(results.get(id)?.content);
  };

  let count = 0;
  let toolNames: string[] = [];
  let request: string | undefined;
  let result: string | undefined;
  let results = new Map<string, any>();
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role === "tool") {
      results.set(message.tool_call_id, message);
      continue;
    }
    if (message?.role === "system") continue;
    const calls = message?.role === "assistant" ? callsOf(message) : [];
    if (calls.length === 0) break;
    const thisRequest = requestOf(calls);
    if (request !== undefined && thisRequest !== request) break;
    const thisResult = JSON.stringify(calls.map((call) => withoutTimings(resultText(results, call))));
    if (result !== undefined && thisResult !== result) break;
    if (request === undefined) toolNames = [...new Set(calls.map(nameOf))];
    request = thisRequest;
    result = thisResult;
    results = new Map();
    count += 1;
  }
  return { count, toolNames };
}

export function repeatNoticeText(count: number, toolNames: string[]): string {
  return `You have made the same tool call (${toolNames.join(", ")}) ${count} times in a row with the same arguments and got the same result each time. `
    + "Calling it again will not change the result. Use the result you already have: take the next step of the task, try something different, or give your answer.";
}
