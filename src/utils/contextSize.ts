import { countMessagesTokens } from "./utilTokens.js";
import { normalizeUsage, usageOfMessage } from "./usage.js";
import { CONTEXT_SUMMARY_NAME, isSyntheticSummaryMessage } from "./syntheticMessages.js";

const isSummaryBoundary = (message: any): boolean =>
  isSyntheticSummaryMessage(message) || message?.name === CONTEXT_SUMMARY_NAME;

function lastSummaryIndex(messages: readonly any[]): number {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (isSummaryBoundary(messages[index])) return index;
  }
  return -1;
}

/**
 * The size of the context as the provider counted it: the input and output
 * tokens of the latest model call, plus an estimate of what was added after it.
 *
 * The provider's count includes what a text estimate cannot see (tool
 * definitions, the chat template, the model's own tokenizer). `undefined` when
 * no model call reported usage since the last compaction: a count taken before
 * it describes a context that no longer exists.
 */
export function measuredContextTokens(messages: readonly any[]): number | undefined {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (isSummaryBoundary(message)) return undefined;
    if (message?.role !== "assistant") continue;
    const usage = normalizeUsage(usageOfMessage(message));
    if (!usage || usage.prompt_tokens <= 0) continue;
    // Reasoning is mostly not sent back; the next call's own count settles it.
    const answer = Math.max(0, usage.completion_tokens - usage.completion_tokens_details.reasoning_tokens);
    return usage.prompt_tokens + answer + countMessagesTokens(messages.slice(index + 1) as any[]);
  }
  return undefined;
}

/**
 * The summarizer already ran at this point of the run and could not shrink the
 * context. Only a new tool result gives it something else to work on.
 */
export function summarizationExhausted(state: { ctx?: any; toolHistory?: readonly any[] }): boolean {
  if (!state.ctx?.__summarizationExhausted) return false;
  const exhaustedAt = state.ctx.__summarizationExhaustedAtToolCount;
  return typeof exhaustedAt !== "number" || (state.toolHistory || []).length <= exhaustedAt;
}

/** After a compaction, this share of the threshold must be new before a measured size alone asks for another. */
const NEW_MATERIAL_SHARE = 0.2;

/**
 * The context size to compare with a summarization threshold.
 *
 * `counted` are the messages the text estimate covers. The provider's count can
 * only raise that estimate: some providers report input without its cached part.
 *
 * A fixed part of the request (system prompt, tool definitions) cannot be
 * summarized away. When it keeps the measured size over the threshold right
 * after a compaction, the estimate is used until enough new material has
 * arrived, so the run does not pay for a summary after every tool call.
 */
export function contextTokensForThreshold(messages: readonly any[], counted: any[], threshold: number): number {
  const estimate = countMessagesTokens(counted);
  if (estimate > threshold) return estimate;
  const measured = measuredContextTokens(messages);
  if (measured === undefined || measured <= estimate) return estimate;
  const summaryIndex = lastSummaryIndex(messages);
  if (summaryIndex >= 0) {
    const added = countMessagesTokens(messages.slice(summaryIndex + 1) as any[]);
    if (added < threshold * NEW_MATERIAL_SHARE) return estimate;
  }
  return measured;
}
