/**
 * Detects synthetic summarization messages injected by the contextSummarize node.
 * Shared across agent.ts, decisions.ts, and contextSummarize.ts to avoid duplication.
 */
export function isSyntheticSummaryMessage(message: any): boolean {
  if (!message) return false;
  if (message.role === 'tool' && message.name === 'summarize_context') {
    return true;
  }

  if (message.role === 'assistant' && Array.isArray(message.tool_calls)) {
    return message.tool_calls.some((toolCall: any) => {
      const toolName = toolCall?.function?.name || toolCall?.name;
      return toolName === 'summarize_context';
    });
  }

  return false;
}

/** `name` of the user message that carries the context summary in a model view. */
export const CONTEXT_SUMMARY_NAME = 'context_summary';
/** `name` of a memory notice: recalled memory facts, kept in the transcript where they were read. */
export const MEMORY_CONTEXT_NAME = 'memory_context';

/**
 * Index of the latest compaction boundary in `messages`: the assistant half of
 * the newest synthetic `summarize_context` exchange (its tool half follows it),
 * or -1 when the history was never summarized.
 *
 * The boundary is the one place where the history before it legitimately
 * changes (tool results are archived into placeholders, the summary stands in
 * for what came before). Whatever must stay byte-stable between two requests
 * (the prompt cache, signed thinking) is judged relative to it.
 */
export function latestCompactionBoundary(messages: readonly any[]): number {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role === 'assistant' && isSyntheticSummaryMessage(message)) return index;
  }
  // A tool half without its assistant half (an edited history) marks it on its own.
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (isSyntheticSummaryMessage(messages[index])) return index;
  }
  return -1;
}

/**
 * True for a tool result the summarizer replaced with a placeholder (its
 * content now lives in the summary and in the archived tool history).
 * Shared by the summarizer and the `summary_only` context view.
 */
export function isCompactedToolContent(content: unknown): boolean {
  return typeof content === 'string'
    && (
      content === 'SUMMARIZED'
      || content.startsWith('SUMMARIZED_TOOL_RESPONSE')
      || content.startsWith('ARCHIVED_TOOL_RESPONSE')
      || content.startsWith('STRUCTURED_TOOL_RESPONSE')
      || content.startsWith('DROPPED_TOOL_RESPONSE')
    );
}
