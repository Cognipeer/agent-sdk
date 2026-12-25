/**
 * Pairs every tool call of a model request with exactly one result.
 *
 * Providers want an assistant turn's `tool_calls` answered right after it, one
 * result per call. The transcript does not always look like that: a turn that
 * paused for a person gets the paused call's result after the results of the
 * calls that ran beside it, and a run that stopped mid-tool has no result at
 * all for some calls.
 */

/** What the model reads for a call whose result the transcript does not have. */
export const MISSING_TOOL_RESULT =
  "SUMMARIZED/DEFERRED: tool result missing in transcript; inserted placeholder for tool_result adjacency.";

function toolUsesOf(message: any): Array<{ id: string; name?: string }> {
  const calls = message?.tool_calls || message?.additional_kwargs?.tool_calls;
  if (!Array.isArray(calls)) return [];
  const seen = new Set<string>();
  const uses: Array<{ id: string; name?: string }> = [];
  for (const call of calls) {
    const id = call?.id;
    if (typeof id !== "string" || id.length === 0 || seen.has(id)) continue;
    seen.add(id);
    uses.push({ id, name: call?.function?.name || call?.name });
  }
  return uses;
}

/**
 * The same messages with each assistant turn followed by the results of its own
 * calls, in the order of the calls. A call without a result gets a placeholder,
 * only that call; a second result for a call and a result whose call is not in
 * the request are left out. The input is not changed.
 *
 * A result belongs to the latest assistant turn before it that made the call:
 * some providers count their call ids from zero again on every turn.
 */
export function pairToolResults(messages: any[]): any[] {
  if (!Array.isArray(messages)) return [];

  const resultsByTurn = new Map<any, Map<string, any>>();
  const openTurnOf = new Map<string, Map<string, any>>();
  for (const message of messages) {
    if (message?.role === "assistant") {
      const uses = toolUsesOf(message);
      if (uses.length === 0) continue;
      const results = new Map<string, any>();
      resultsByTurn.set(message, results);
      for (const use of uses) openTurnOf.set(use.id, results);
    } else if (message?.role === "tool") {
      const results = openTurnOf.get(message.tool_call_id);
      if (results && !results.has(message.tool_call_id)) results.set(message.tool_call_id, message);
    }
  }

  const paired: any[] = [];
  for (const message of messages) {
    if (message?.role === "tool") continue;
    paired.push(message);
    const results = resultsByTurn.get(message);
    if (!results) continue;
    for (const use of toolUsesOf(message)) {
      paired.push(
        results.get(use.id) ?? {
          role: "tool",
          name: use.name || "unknown_tool",
          tool_call_id: use.id,
          content: MISSING_TOOL_RESULT,
        }
      );
    }
  }
  return paired;
}
