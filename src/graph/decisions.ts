import { SmartState, SmartAgentOptions } from "../types.js";
import { contextTokensForThreshold, summarizationExhausted } from "../utils/contextSize.js";
import { isSyntheticSummaryMessage } from "../utils/syntheticMessages.js";
import { getResolvedSmartConfig } from "../smart/runtimeConfig.js";

/** Shared helper to compute whether we exceed token limit */
function needsSummarization(state: SmartState, opts: SmartAgentOptions, summarizationEnabled: boolean): boolean {
  if (!summarizationEnabled) {
    return false;
  }

  if ((state.ctx as any)?.__needsSummarization) {
    return true;
  }

  // The pass that just failed or found nothing would only be paid for again.
  if (summarizationExhausted(state)) return false;

  const resolved = getResolvedSmartConfig(opts, state.agent as any);
  if (!resolved.summarization.enable) {
    return false;
  }

  const maxTok = resolved.summarization.summaryTriggerTokens;

  try {
    const filtered = (state.messages || []).filter((message: any) => !isSyntheticSummaryMessage(message));
    return contextTokensForThreshold(state.messages || [], filtered, maxTok) > maxTok;
  } catch {
    return false;
  }
}

export function resolverDecisionFactory(opts: SmartAgentOptions, summarizationEnabled: boolean) {
  return function resolverDecision(state: SmartState) {
    return needsSummarization(state, opts, summarizationEnabled) ? "contextSummarize" : "agent";
  };
}

export function toolsDecisionFactory(opts: SmartAgentOptions, summarizationEnabled: boolean) {
  return function toolsDecision(state: SmartState) {
    const max = (opts.limits?.maxToolCalls ?? 10) as number;
    const count = state.toolCallCount || 0;
    if (count >= max) return "toolLimitFinalize";
    return needsSummarization(state, opts, summarizationEnabled) ? "contextSummarize" : "agent";
  };
}