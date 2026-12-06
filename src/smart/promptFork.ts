/**
 * The agent's last model call, kept so a side call can send the same request
 * with its own question appended.
 *
 * A provider caches a request by its prefix: tools, system, then the messages,
 * and a different `tool_choice`, thinking or effort setting voids the cached
 * messages. A summarizer that builds a request of its own (another system
 * prompt, no tools, the conversation as text) pays the whole conversation at the
 * full input price. Sent as the agent's own last request (same bound tools,
 * same parameters, the same messages) plus what came after it and one more user
 * message with the question, it is read from the cache.
 *
 * Kept per model object (a runtime may be cloned when its tools change; the
 * model it calls is the same object), in a WeakMap so nothing outlives the model.
 */

export type ModelCallRecord = {
  /** What the call was made on: the model with this call's tools bound. */
  model: { invoke: (messages: any[], options?: any) => Promise<any> };
  /** The messages exactly as they were sent. */
  messages: any[];
  /** The call options exactly as they were sent. */
  params: Record<string, any>;
  /** The ids of the tool calls the answer made, in order (empty: a final answer). */
  toolCallIds: string[];
  /** The call asked for a reply format (structured output): it cannot be reused for another question. */
  replyShaped: boolean;
};

const records = new WeakMap<object, ModelCallRecord>();

export function recordModelCall(baseModel: unknown, record: ModelCallRecord): void {
  if (!baseModel || typeof baseModel !== "object") return;
  records.set(baseModel, record);
}

export function lastModelCall(baseModel: unknown): ModelCallRecord | undefined {
  if (!baseModel || typeof baseModel !== "object") return undefined;
  return records.get(baseModel);
}

function toolCallIdsOf(message: any): string[] {
  const calls = Array.isArray(message?.tool_calls) ? message.tool_calls : [];
  return calls.map((call: any) => call?.id).filter((id: unknown): id is string => typeof id === "string" && id.length > 0);
}

/**
 * The messages of a request that continues `record`: its messages, then the
 * transcript from the answer it got onward (that answer, its tool results and
 * anything added after them), then `ask`. Undefined when the transcript does not
 * continue that call: its answer made no tool call, or the newest assistant turn
 * in `messages` is not that answer, or it asked for a reply format.
 */
export function forkMessages(record: ModelCallRecord, messages: readonly any[], ask: any): any[] | undefined {
  if (record.replyShaped || record.toolCallIds.length === 0) return undefined;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role !== "assistant") continue;
    const ids = toolCallIdsOf(message);
    if (ids.length !== record.toolCallIds.length || ids.some((id, k) => id !== record.toolCallIds[k])) return undefined;
    return [...record.messages, ...messages.slice(index), ask];
  }
  return undefined;
}

