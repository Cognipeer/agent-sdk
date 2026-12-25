/**
 * The request after a pause among parallel tool calls.
 *
 * The model asks for several tools in one turn and some of them wait for a
 * person. The calls that could run have their results already, so a paused
 * call's result is appended after them and the results are no longer in the
 * order of the calls. The request builder used to read that as "the results are
 * missing" when the FIRST call's result was not the next message, and put a
 * placeholder for every call in front of the real results. Each call then had
 * two results, and Claude refuses that: "each tool_use must have a single
 * result". The transcript kept its order, so every later turn failed the same way.
 */
import { describe, it, expect } from "vitest";
import { z } from "zod";
import { createSmartAgent, createTool } from "../../src/index.js";
import { MISSING_TOOL_RESULT } from "../../src/utils/toolPairing.js";

const IDS = ["c1", "c2", "c3", "c4"];

function setup() {
  const requests: any[][] = [];
  const model: any = {
    modelName: "scripted",
    bindTools: () => model,
    async invoke(messages: any[]) {
      requests.push(JSON.parse(JSON.stringify(messages)));
      if (requests.length > 1) return { role: "assistant", content: "done" };
      return {
        role: "assistant",
        content: "",
        tool_calls: IDS.map((id, index) => ({
          id,
          type: "function",
          // Not the first call: the paused calls' results then end up around the first one's.
          function: { name: index % 2 === 1 ? "guarded" : "open", arguments: JSON.stringify({ id }) },
        })),
      };
    },
  };
  const tool = (name: string, needsApproval: boolean) =>
    createTool({
      name,
      description: name,
      schema: z.object({ id: z.string() }),
      needsApproval,
      func: async ({ id }: { id: string }) => `ran ${id}`,
    });
  const agent = createSmartAgent({ model, tools: [tool("guarded", true), tool("open", false)] } as any);
  return { agent: agent as any, requests };
}

/** Answers every open approval, all of one pause together, until the run ends. */
async function run(agent: any, approve: (id: string) => boolean) {
  let result = await agent.invoke({ messages: [{ role: "user", content: "go" }] });
  for (let guard = 0; guard < IDS.length; guard += 1) {
    let state = JSON.parse(JSON.stringify({ ...result.state, agent: undefined }));
    const pending = (state.pendingApprovals ?? []).filter((entry: any) => entry.status === "pending");
    if (pending.length === 0) break;
    for (const entry of pending) state = agent.resolveToolApproval(state, { id: entry.id, approved: approve(entry.toolCallId) });
    result = await agent.invoke(state);
  }
  return result;
}

const resultsIn = (messages: any[]) => {
  const at = messages.findIndex((m) => m.role === "assistant" && m.tool_calls?.length);
  return messages.slice(at + 1).filter((m) => m.role === "tool");
};

describe("the request after a pause among parallel tool calls", () => {
  it("has one result per call, in the order of the calls, when every call was approved", async () => {
    const { agent, requests } = setup();
    const result = await run(agent, () => true);
    expect(result.content).toBe("done");
    const results = resultsIn(requests.at(-1)!);
    expect(results.map((m) => m.tool_call_id)).toEqual(IDS);
    expect(results.map((m) => m.content)).toEqual(IDS.map((id) => `ran ${id}`));
  });

  it("does so when one of the paused calls was denied", async () => {
    const { agent, requests } = setup();
    await run(agent, (id) => id !== "c2");
    const results = resultsIn(requests.at(-1)!);
    expect(results.map((m) => m.tool_call_id)).toEqual(IDS);
    expect(results.some((m) => m.content === MISSING_TOOL_RESULT)).toBe(false);
  });

  it("repairs a transcript that was stored with its results out of order", async () => {
    const { agent, requests } = setup();
    requests.push([]); // the scripted model answers at once
    const calls = IDS.map((id) => ({ id, type: "function", function: { name: "open", arguments: JSON.stringify({ id }) } }));
    const stored = ["c2", "c4", "c1", "c3"].map((id) => ({ role: "tool", name: "open", tool_call_id: id, content: `ran ${id}` }));
    await agent.invoke({
      messages: [
        { role: "user", content: "go" },
        { role: "assistant", content: "", tool_calls: calls },
        ...stored,
        { role: "assistant", content: "first answer" },
        { role: "user", content: "and now?" },
      ],
    });
    const results = resultsIn(requests.at(-1)!);
    expect(results.map((m) => [m.tool_call_id, m.content])).toEqual(IDS.map((id) => [id, `ran ${id}`]));
  });
});
