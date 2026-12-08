/**
 * Gemini 3 behind the OpenAI-compatible endpoint returns a function call's thought
 * signature as `tool_calls[].extra_content.google.thought_signature` and rejects the
 * next request (400 "Function call is missing a thought_signature") unless the same
 * field comes back on that tool call. Streamed and non-streamed responses both keep it.
 */
import { describe, it, expect } from "vitest";
import { OpenAICompatibleProvider } from "../../../src/providers/openaiCompatible.js";
import { fromNativeProvider } from "../../../src/providers/adapter.js";

const MODEL = "gemini-3.5-flash";
const SIG = "CiQBjz1rX0signature==";
const extra = (sig: string) => ({ google: { thought_signature: sig } });

const json = (o: any) => new Response(JSON.stringify(o), { status: 200, headers: { "content-type": "application/json" } });
const sse = (...objs: any[]) =>
  new Response(objs.map((o) => `data: ${JSON.stringify(o)}\n\n`).join("") + "data: [DONE]\n\n", {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });

const toolCallReply = () => json({
  id: "r1",
  model: MODEL,
  choices: [{
    message: {
      role: "assistant",
      content: null,
      tool_calls: [{ id: "call_1", type: "function", function: { name: "manage_plan", arguments: '{"step":1}' }, extra_content: extra(SIG) }],
    },
    finish_reason: "tool_calls",
  }],
});
const toolCallStream = () => sse(
  { id: "r1", model: MODEL, choices: [{ index: 0, delta: { role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "manage_plan", arguments: '{"step":1}' }, extra_content: extra(SIG) }] } }] },
  { id: "r1", model: MODEL, choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
);
const done = () => json({ id: "r2", model: MODEL, choices: [{ message: { role: "assistant", content: "done" }, finish_reason: "stop" }] });

function compat(first: () => Response) {
  const bodies: any[] = [];
  const replies = [first, done];
  let i = 0;
  const fetchImpl = (async (_u: any, init: any) => {
    bodies.push(JSON.parse(init.body));
    return replies[Math.min(i++, replies.length - 1)]();
  }) as typeof fetch;
  const provider = new OpenAICompatibleProvider({ provider: "openai-compatible", apiKey: "k", baseURL: "http://x/v1", fetch: fetchImpl, retry: { maxRetries: 0 } });
  return { model: fromNativeProvider(provider, { model: MODEL }) as any, bodies };
}

async function last<T>(it: AsyncIterable<T>): Promise<T> {
  let out!: T;
  for await (const x of it) out = x;
  return out;
}

const followUp = (assistant: any) => [
  { role: "user", content: "plan it" },
  assistant,
  { role: "tool", tool_call_id: "call_1", content: "ok" },
];

describe("OpenAI-compatible: Gemini thought signatures on tool calls", () => {
  it("non-stream: the signature is read and sent back on the tool call", async () => {
    const { model, bodies } = compat(toolCallReply);
    const first = await model.invoke([{ role: "user", content: "plan it" }]);
    expect(first.tool_calls[0].thoughtSignature).toBe(SIG);

    await model.invoke(followUp(first));
    expect(bodies[1].messages[1].tool_calls[0]).toEqual({
      id: "call_1",
      type: "function",
      function: { name: "manage_plan", arguments: '{"step":1}' },
      extra_content: extra(SIG),
    });
  });

  it("stream: the signature is read and sent back on the tool call", async () => {
    const { model, bodies } = compat(toolCallStream);
    const final = await last<any>(model.stream([{ role: "user", content: "plan it" }]));
    expect(final.tool_calls[0].thoughtSignature).toBe(SIG);

    await model.invoke(followUp(final));
    expect(bodies[1].messages[1].tool_calls[0].extra_content).toEqual(extra(SIG));
  });

  it("a tool call without a signature gets no extra_content", async () => {
    const { model, bodies } = compat(toolCallReply);
    await model.invoke(followUp({ role: "assistant", content: "", tool_calls: [{ id: "call_1", type: "function", function: { name: "manage_plan", arguments: "{}" } }] }));
    expect(bodies[0].messages[1].tool_calls[0]).not.toHaveProperty("extra_content");
  });
});
