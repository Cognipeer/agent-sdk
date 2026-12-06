import type { BaseMessage, MemoryFact, ResolvedSmartAgentConfig, SmartState, StructuredSummary } from "../types.js";
import { countApproxTokens } from "../utils/utilTokens.js";
import { getModelName } from "../utils/tracing.js";
import { resolveMessageCapabilities } from "../models/rules.js";
import { extractMessageText } from "../utils/content.js";
import {
  CONTEXT_SUMMARY_NAME,
  MEMORY_CONTEXT_NAME,
  isSyntheticSummaryMessage,
  latestCompactionBoundary,
} from "../utils/syntheticMessages.js";

/** The summary message is a user message by role only: it is not a turn and not the run's anchor. */
function isSummaryMessage(message: BaseMessage | undefined): boolean {
  return message?.role === "user" && message?.name === CONTEXT_SUMMARY_NAME;
}

function isRealUserMessage(message: BaseMessage | undefined): boolean {
  return message?.role === "user" && !isSummaryMessage(message);
}

function collectRecentTurns(messages: BaseMessage[], lastTurnsToKeep: number): BaseMessage[] {
  if (lastTurnsToKeep <= 0) return [];
  const systemPrefix = messages.filter((message, index) => index === 0 && message.role === "system");
  const body = systemPrefix.length > 0 ? messages.slice(1) : [...messages];

  // Count total user turns to detect single-user-turn scenarios (e.g. worker agents).
  const totalUserTurns = body.filter(isRealUserMessage).length;

  // When there are fewer user turns than lastTurnsToKeep (typical for worker agents
  // that start with a single user message and then loop assistant→tool cycles),
  // count assistant messages as interaction rounds instead. This prevents the hybrid
  // policy from keeping ALL messages and forcing clampToBudget to do destructive
  // truncation that breaks tool_call/tool_result adjacency.
  const countAssistantTurns = totalUserTurns < lastTurnsToKeep;

  let turnCount = 0;
  const collected: BaseMessage[] = [];

  for (let index = body.length - 1; index >= 0; index -= 1) {
    const message = body[index];
    collected.unshift(message);

    const isTurnBoundary = countAssistantTurns
      ? message.role === "assistant"
      : isRealUserMessage(message);

    if (isTurnBoundary) {
      turnCount += 1;
      if (turnCount >= lastTurnsToKeep) break;
    }
  }

  // The first user message is the run's context anchor (the original task /
  // instruction). It must survive the turn window in BOTH counting modes:
  // restricting this to countAssistantTurns runs dropped the anchor for any
  // conversation with more user turns than the window (prod incident class:
  // the agent concluded "no task was provided" mid-run and stalled or re-asked).
  // The summary survives it too: it stands in for every turn older than itself.
  if (collected.length > 0) {
    const kept = new Set<BaseMessage>(collected);
    const firstUserMsg = body.find(isRealUserMessage);
    if (firstUserMsg) kept.add(firstUserMsg);
    const summary = body.find(isSummaryMessage);
    if (summary) kept.add(summary);
    if (kept.size !== collected.length) {
      return [...systemPrefix, ...body.filter((message) => kept.has(message))];
    }
  }

  return [...systemPrefix, ...collected];
}

export function renderStructuredSummary(summary: StructuredSummary | undefined): string {
  if (!summary) return "";
  const lines = ["Context summary:"];
  // Standing instructions first: they constrain every later turn, and they are
  // the part of the conversation a summary must never paraphrase away.
  if (summary.user_directives && summary.user_directives.length > 0) {
    lines.push("User directives (still in force — follow them):");
    lines.push(...summary.user_directives.map((directive) => `- ${directive}`));
  }
  if (summary.stable_facts.length > 0) {
    lines.push("Stable facts:");
    lines.push(...summary.stable_facts.map((fact) => `- ${fact.key}: ${fact.value}`));
  }
  if (summary.active_goals.length > 0) {
    lines.push("Active goals:");
    lines.push(...summary.active_goals.map((goal) => `- ${goal}`));
  }
  if (summary.open_questions.length > 0) {
    lines.push("Open questions:");
    lines.push(...summary.open_questions.map((question) => `- ${question}`));
  }
  // discarded_obsolete items are intentionally NOT rendered back into the context.
  // They are already obsolete and including them wastes tokens.
  return lines.join("\n");
}

export function renderMemoryBlock(facts: MemoryFact[] | undefined): string {
  if (!facts || facts.length === 0) return "";
  return [
    "Retrieved memory:",
    ...facts.map((fact) => `- ${fact.key}: ${fact.value}`),
  ].join("\n");
}

/**
 * The note that follows the summary. The summary travels as a USER message
 * (the shape every major agent harness uses, and the one Anthropic recommends
 * for client-side compaction): a system message would give text distilled from
 * tool output and documents system authority, cannot sit mid-conversation on
 * strict open-weight chat templates ("System message must be at the
 * beginning"), and, moved into a provider's top-level system field, rewrites
 * the head of every later request (no prompt cache, every signed thinking
 * block invalid). The note keeps the model from answering the summary itself.
 */
const SUMMARY_NOTE =
  "The earlier part of this conversation was condensed into the summary above to save space. " +
  "It is context, not a new message from the user: continue from where the conversation left off.";

export function renderSummaryMessage(summaryText: string): BaseMessage {
  return {
    role: "user",
    name: CONTEXT_SUMMARY_NAME,
    content: `<context_summary>\n${summaryText}\n</context_summary>\n${SUMMARY_NOTE}`,
  };
}

function isMemoryNotice(message: BaseMessage): boolean {
  return message?.role === "system" && message?.name === MEMORY_CONTEXT_NAME;
}

/**
 * Where the summary goes in `messages` (indices of `messages` itself), or -1
 * when it was never summarized.
 *
 * At the latest compaction boundary, which is where the run was when it was
 * summarized. One exception: when no assistant message sits between the latest
 * user message and the boundary (the history was summarized before the model
 * answered that message), the summary goes BEFORE that user message, so the
 * question stays the last thing the user said.
 *
 * Everything before this point is the summarized past: it may have changed at
 * the compaction (archived tool results), so nothing in it that depends on its
 * own prefix (signed thinking) is sent again, and memory notices in it are
 * superseded by the ones shown after it.
 */
export function summaryInsertionPoint(messages: readonly BaseMessage[]): number {
  const boundary = latestCompactionBoundary(messages);
  // A history carried as the model saw it (a host that stored the returned
  // messages) holds its summary as a message already: that is the point, unless
  // a newer pass ran after it.
  const carried = lastSummaryMessageIndex(messages);
  if (carried > boundary) return carried;
  if (boundary < 0) return -1;
  for (let index = boundary - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (isSyntheticSummaryMessage(message)) continue;
    if (message.role === "assistant") return boundary;
    if (isRealUserMessage(message)) return index;
  }
  return boundary;
}

/** Index of the newest summary message in `messages` (a carried model view), or -1. */
function lastSummaryMessageIndex(messages: readonly BaseMessage[]): number {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (isSummaryMessage(messages[index])) return index;
  }
  return -1;
}

/** True for signed provider reasoning that only verifies against an unchanged prefix. */
function hasReplayableReasoning(message: BaseMessage): boolean {
  return message.role === "assistant" && Array.isArray((message as any).reasoning?.blocks) && (message as any).reasoning.blocks.length > 0;
}

/** The message without its signed reasoning blocks; a readable summary of the reasoning stays. */
function withoutReasoningBlocks(message: BaseMessage): BaseMessage {
  const { reasoning, ...rest } = message as any;
  const summary = reasoning?.summary;
  return (typeof summary === "string" && summary.length > 0 ? { ...rest, reasoning: { summary } } : rest) as BaseMessage;
}

/** The text of the latest synthetic summary result, for a state that lost its summary records. */
function syntheticSummaryText(messages: readonly BaseMessage[]): string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.role === "tool" && isSyntheticSummaryMessage(message)) return extractMessageText(message);
  }
  return "";
}

/**
 * The conversation (without the leading system prompt) as the model sees it
 * once it has been summarized:
 *
 *  - the summary is a user message at `summaryInsertionPoint`, in place of the
 *    synthetic `summarize_context` exchanges (all of them: the latest summary
 *    carries the earlier ones forward);
 *  - before that point, assistant turns are sent without their signed
 *    reasoning blocks. The compaction rewrote what came before them (archived
 *    tool results), and a signed thinking block only verifies against the
 *    exact prefix it was produced with: replaying one is a 400 on the models
 *    that check it ("bound to a different conversation") and wasted input
 *    elsewhere. Taking out every block before the point is always a valid
 *    history. The one exception is for models whose API requires the thinking
 *    of the tool round it continues (`keepOpenRoundThinking`: Claude without
 *    the binding check): the latest assistant turn before the boundary keeps
 *    its thinking when it called tools, for good, so the request stays the same;
 *  - memory notices and older summary messages before that point are dropped;
 *    the facts are shown again after it.
 *
 * A history carried as the model saw it already holds its summary as a user
 * message: it stays where it is, and the same rules apply before it.
 *
 * All of it is a pure function of the stored history, so between two
 * compactions every request extends the previous one (prompt cache hits, and
 * thinking produced after the boundary stays valid).
 */
function prepareSummarizedBody(all: BaseMessage[], summaryText: string, opts: { keepOpenRoundThinking: boolean }): BaseMessage[] {
  const boundary = latestCompactionBoundary(all);
  const carried = lastSummaryMessageIndex(all);
  let insertAt: number;
  let summary: BaseMessage | undefined;
  if (carried > boundary) {
    insertAt = carried;
  } else {
    const text = summaryText || syntheticSummaryText(all);
    if (!text) return all;
    insertAt = summaryInsertionPoint(all);
    if (insertAt < 0) {
      // Summary records without the exchange (a host that rebuilt the history):
      // the head of the conversation is the one stable place for it.
      return [renderSummaryMessage(text), ...all];
    }
    summary = renderSummaryMessage(text);
  }
  const point = Math.max(boundary, carried);
  let openRound = -1;
  if (opts.keepOpenRoundThinking && insertAt === point) {
    for (let index = point - 1; index >= 0; index -= 1) {
      const message = all[index];
      if (isSyntheticSummaryMessage(message)) continue;
      if (message.role === "assistant") {
        if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) openRound = index;
        break;
      }
    }
  }

  const out: BaseMessage[] = [];
  for (let index = 0; index < all.length; index += 1) {
    if (summary && index === insertAt) out.push(summary);
    const message = all[index];
    if (isSyntheticSummaryMessage(message)) continue;
    if (index < insertAt) {
      // An older summary: the newer one carries it forward.
      if (isSummaryMessage(message)) continue;
      if (isMemoryNotice(message)) continue;
      // Reflections are append-only notes; the summary carries the run past them.
      if (message.role === "system" && message.name === "agent_reflection") continue;
      if (index !== openRound && hasReplayableReasoning(message)) {
        out.push(withoutReasoningBlocks(message));
        continue;
      }
    }
    out.push(message);
  }
  return out;
}

function factKey(fact: { key?: unknown; value?: unknown }): string {
  return `${String(fact?.key ?? "")}\u0000${String(fact?.value ?? "")}`;
}

/**
 * Appends a memory notice for the recalled facts the transcript does not show yet.
 *
 * Memory used to be rendered into the head of every request from the current
 * recall. A recall depends on the latest question, so the head changed nearly
 * every turn: the provider cache missed from there on, and on Claude every
 * signed thinking block after it became invalid. A notice is appended ONCE,
 * where the facts were read, and stays there byte for byte; a later recall
 * appends only the facts that are new since the latest compaction boundary
 * (the boundary drops older notices from the view, so their facts are shown
 * again after it). Returns `messages` unchanged when nothing is new.
 */
export function appendMemoryNotice(messages: BaseMessage[], facts: MemoryFact[] | undefined): BaseMessage[] {
  if (!facts || facts.length === 0) return messages;
  const shown = new Set<string>();
  for (let index = Math.max(0, summaryInsertionPoint(messages)); index < messages.length; index += 1) {
    const message = messages[index];
    if (!isMemoryNotice(message)) continue;
    const listed = (message as any).metadata?.memoryFacts;
    if (Array.isArray(listed)) for (const fact of listed) shown.add(factKey(fact));
  }
  const fresh = facts.filter((fact) => !shown.has(factKey(fact)));
  if (fresh.length === 0) return messages;
  const notice: BaseMessage = {
    role: "system",
    name: MEMORY_CONTEXT_NAME,
    content: renderMemoryBlock(fresh),
    metadata: { memoryFacts: fresh.map((fact) => ({ key: fact.key, value: fact.value })) },
  };
  return [...messages, notice];
}

/**
 * True for messages the clamp must NEVER remove:
 *  - system messages (the agent's instructions, synthetic context_summary /
 *    memory_context blocks, structured-output nudges — all small and load-bearing),
 *  - the FIRST user message (the run's context anchor: the original task or
 *    instruction; dropping it made agents "lose" their task mid-run, conclude
 *    no task was provided, and stall or bounce questions back to the user).
 */
function isClampProtected(message: BaseMessage, index: number, firstUserIndex: number): boolean {
  if (message.role === "system") return true;
  if (index === firstUserIndex) return true;
  // The summary stands in for everything older; dropping it loses all of that at once.
  if (message.role === "user" && message.name === CONTEXT_SUMMARY_NAME) return true;
  return false;
}

function clampToBudget(messages: BaseMessage[], maxContextTokens: number): BaseMessage[] {
  let working = [...messages];

  while (working.length > 2) {
    const tokenCount = countApproxTokens(working.map(extractMessageText).join("\n"));
    if (tokenCount <= maxContextTokens) return working;

    // Find the oldest DROPPABLE message: skip every protected message (system
    // blocks wherever they sit, plus the first user message — the context
    // anchor). Previously only messages[0] was protected when it was a system
    // message, so the first casualty of an over-budget run was the user
    // message carrying the original task.
    const firstUserIndex = working.findIndex((message) => message.role === "user");
    const firstNonSystem = working.findIndex((message, index) => !isClampProtected(message, index, firstUserIndex));
    if (firstNonSystem < 0) break;

    const target = working[firstNonSystem];

    // When removing an assistant message with tool_calls, also remove its
    // corresponding tool result messages to preserve message adjacency.
    // Orphan tool messages cause "tool must follow assistant with tool_calls" errors
    // and confuse the model with placeholder messages.
    if (target.role === "assistant" && Array.isArray(target.tool_calls) && target.tool_calls.length > 0) {
      const toolCallIds = new Set(
        target.tool_calls.map((tc: any) => tc.id).filter(Boolean)
      );
      // Remove assistant + its tool results as a group
      working = working.filter((m, idx) => {
        if (idx === firstNonSystem) return false;
        if (m.role === "tool" && m.tool_call_id && toolCallIds.has(m.tool_call_id)) return false;
        return true;
      });
    } else if (target.role === "tool") {
      // If the target is a tool message, also remove its parent assistant message
      // to avoid leaving an assistant with a dangling tool_call reference.
      const toolCallId = target.tool_call_id;
      let parentIdx = -1;
      if (toolCallId) {
        for (let i = firstNonSystem - 1; i >= 0; i--) {
          const m = working[i];
          if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.some((tc: any) => tc.id === toolCallId)) {
            parentIdx = i;
            break;
          }
        }
      }
      if (parentIdx >= 0) {
        // Remove the entire assistant + all its tool results as a group
        const parent = working[parentIdx];
        const parentToolCallIds = new Set(
          (parent.tool_calls || []).map((tc: any) => tc.id).filter(Boolean)
        );
        working = working.filter((m, idx) => {
          if (idx === parentIdx) return false;
          if (m.role === "tool" && m.tool_call_id && parentToolCallIds.has(m.tool_call_id)) return false;
          return true;
        });
      } else {
        // Orphan tool message — safe to remove alone
        working.splice(firstNonSystem, 1);
      }
    } else {
      working.splice(firstNonSystem, 1);
    }
  }
  return working;
}

/**
 * The `summary_only` view: the summary stands in for PAST turns; the current
 * turn is sent as it is.
 *
 *  - The FIRST user message (the run's instruction anchor) is always kept —
 *    the old `.slice(-2)` dropped it, so a standing instruction given there
 *    ("answer in Turkish", "never touch prod") vanished on the third turn.
 *  - The CURRENT turn — the last user message and everything after it — is
 *    kept whole, tool calls and results included. The old view filtered tool
 *    messages out entirely, so inside a run the model never saw the output of
 *    the tool it had just called (and asked for it again), and a kept
 *    assistant turn with `tool_calls` but no results was an invalid request
 *    for most providers. Results the summarizer compacted stay as their small
 *    placeholders: they are the trail of what the run already did (which
 *    pages it read, which queries it ran), and without that trail a model
 *    re-does work it cannot see it did. The summarizer's latest, protected
 *    tool turn stays in full even though its marker is appended after it.
 *  - Earlier turns are represented by the summary, EXCEPT those after the
 *    latest summarization point: nobody has summarized them yet.
 *  - The synthetic summarize_context exchange itself is gone already: the
 *    summary message stands in its place (`prepareSummarizedBody`).
 *  - Until a first summary exists there is nothing to stand in for the past,
 *    so the view is the hybrid turn window — dropping turns nobody has
 *    summarized would lose them outright.
 */
function collectSummaryOnlyBody(body: BaseMessage[], lastTurnsToKeep: number): BaseMessage[] {
  const summaryIndex = body.findIndex(isSummaryMessage);
  if (summaryIndex < 0) {
    return collectRecentTurns(body, Math.max(1, lastTurnsToKeep));
  }

  let lastUserIndex = -1;
  for (let index = body.length - 1; index >= 0; index -= 1) {
    if (isRealUserMessage(body[index])) {
      lastUserIndex = index;
      break;
    }
  }

  const keep = new Set<number>();
  const firstUserIndex = body.findIndex(isRealUserMessage);
  if (firstUserIndex >= 0) keep.add(firstUserIndex);
  keep.add(summaryIndex);
  const verbatimFrom = Math.min(lastUserIndex >= 0 ? lastUserIndex : body.length, summaryIndex);
  for (let index = Math.max(0, verbatimFrom); index < body.length; index += 1) keep.add(index);

  return body.filter((_, index) => keep.has(index));
}

/**
 * The messages one model request is built from.
 *
 * The leading system prompt goes first and nothing is ever added to it: every
 * other piece of context (the summary, recalled memory, plugin context) sits in
 * the conversation where it arose, so the head of the request — the part a
 * provider caches and the part signed thinking is bound to — stays the same for
 * the whole conversation.
 *
 * Recalled memory is in the conversation already: the smart agent appends a
 * memory notice where facts are read (`appendMemoryNotice`).
 */
export function buildModelMessages(state: SmartState, config: ResolvedSmartAgentConfig): BaseMessage[] {
  const rawMessages = (state.messages || []) as BaseMessage[];
  if (config.context.policy === "raw") {
    // "raw" keeps the conversation exactly as it is, memory notices included.
    return clampToBudget(rawMessages, config.limits.maxContextTokens);
  }

  const latestSummary = state.summaryRecords?.[state.summaryRecords.length - 1];
  const summaryText = renderStructuredSummary(latestSummary);
  const systemMessage = rawMessages[0]?.role === "system" ? rawMessages[0] : undefined;
  // A model that checks the thinking binding takes a history with every block
  // before the summary removed; older Claude needs the thinking of the round it continues.
  const modelId = getModelName((state.agent as any)?.model);
  const keepOpenRoundThinking = resolveMessageCapabilities(modelId).thinkingBinding !== true;
  const conversation = prepareSummarizedBody(systemMessage ? rawMessages.slice(1) : rawMessages, summaryText, { keepOpenRoundThinking });
  const body = config.context.policy === "summary_only"
    ? collectSummaryOnlyBody(conversation, config.context.lastTurnsToKeep)
    : collectRecentTurns(conversation, config.context.lastTurnsToKeep);

  return clampToBudget([...(systemMessage ? [systemMessage] : []), ...body], config.limits.maxContextTokens);
}