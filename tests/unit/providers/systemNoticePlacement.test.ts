/**
 * Where each provider writes a system message that comes after the
 * conversation began (memory, plugin context, a reflection): at its place,
 * never in the top-level system prompt. Claude takes a `role: "system"` entry
 * on the models that support one, only right after a user turn and followed by
 * an assistant turn or nothing; everywhere else it is `<system-reminder>` text
 * on the user side.
 */
import { describe, it, expect, afterEach } from "vitest";
import { AnthropicProvider } from "../../../src/providers/anthropic.js";
import { BedrockProvider } from "../../../src/providers/bedrock.js";
import { VertexProvider } from "../../../src/providers/vertex.js";
import { shapeForStrictTemplates } from "../../../src/providers/openaiCompatible.js";
import { clearLearnedModelRules, resolveModelRule, resolveMessageCapabilities } from "../../../src/models/rules.js";
import { parseModelError, patchFromParsedError } from "../../../src/models/adjust.js";
import type { UnifiedMessage } from "../../../src/providers/types.js";

const OK = { id: "m", type: "message", role: "assistant", model: "c", content: [{ type: "text", text: "ok" }], stop_reason: "end_turn", usage: { input_tokens: 1, output_tokens: 1 } };
const REMINDER = (text: string) => `<system-reminder>\n${text}\n</system-reminder>`;

function anthropic(reply: (body: any, n: number) => Response = () => new Response(JSON.stringify(OK), { status: 200 }), config: Record<string, unknown> = {}) {
  const calls: Array<{ body: any; headers: Record<string, string> }> = [];
  const fetchImpl = (async (_url: unknown, init: any) => {
    const body = JSON.parse(init.body);
    calls.push({ body, headers: init.headers });
    return reply(body, calls.length);
  }) as unknown as typeof fetch;
  const p = new AnthropicProvider({ provider: "anthropic", apiKey: "k", fetch: fetchImpl, retry: { maxRetries: 0 }, ...config } as any);
  return { p, calls };
}

const toolRound: UnifiedMessage[] = [
  { role: "system", content: "rules" },
  { role: "user", content: "find it" },
  { role: "assistant", content: "", toolCalls: [{ id: "t1", name: "search", arguments: "{}" }] },
  { role: "tool", toolCallId: "t1", content: "found" },
];

afterEach(() => clearLearnedModelRules());

describe("model capabilities", () => {
  it("knows which Claude models take mid-conversation system messages and the binding control", () => {
    expect(resolveMessageCapabilities("claude-opus-5-5")).toEqual({ midConversationSystem: true, thinkingBinding: true });
    expect(resolveMessageCapabilities("us.anthropic.claude-sonnet-5-5-v1:0")).toEqual({ midConversationSystem: true, thinkingBinding: true });
    expect(resolveMessageCapabilities("claude-fable-5-2")).toEqual({ midConversationSystem: true, thinkingBinding: true });
    expect(resolveMessageCapabilities("claude-opus-5")).toEqual({ midConversationSystem: true, thinkingBinding: false });
    expect(resolveMessageCapabilities("claude-fable-5")).toEqual({ midConversationSystem: true, thinkingBinding: false });
    // Not Claude Sonnet 5, and nothing the table does not know.
    expect(resolveMessageCapabilities("claude-sonnet-5")).toEqual({});
    expect(resolveMessageCapabilities("claude-sonnet-4-5")).toEqual({});
    expect(resolveMessageCapabilities("gpt-6")).toEqual({});
    expect(resolveModelRule({ provider: "anthropic", model: "claude-haiku-5-5" }).messages).toEqual({ midConversationSystem: true, thinkingBinding: true });
  });
});

describe("Claude: a later system message", () => {
  it("after a tool result, followed by nothing: a system entry", async () => {
    const { p, calls } = anthropic();
    await p.complete({ model: "claude-opus-5-5", messages: [...toolRound, { role: "system", content: "note" }] });
    const msgs = calls[0].body.messages;
    expect(msgs[msgs.length - 1]).toEqual({ role: "system", content: "note" });
    expect(msgs[msgs.length - 2].role).toBe("user");
    expect(calls[0].body.system).toEqual("rules");
  });

  it("a run of them is one entry", async () => {
    const { p, calls } = anthropic();
    await p.complete({ model: "claude-opus-5-5", messages: [{ role: "user", content: "hi" }, { role: "system", content: "a" }, { role: "system", content: "b" }, { role: "assistant", content: "x" }, { role: "user", content: "y" }] });
    expect(calls[0].body.messages).toEqual([
      { role: "user", content: "hi" },
      { role: "system", content: "a\n\nb" },
      { role: "assistant", content: "x" },
      { role: "user", content: "y" },
    ]);
  });

  it("followed by a user turn, or after an assistant turn: reminder text on the user side", async () => {
    const { p, calls } = anthropic();
    await p.complete({
      model: "claude-opus-5-5",
      messages: [
        { role: "user", content: "hi" },
        { role: "system", content: "before user" },
        { role: "user", content: "again" },
        { role: "assistant", content: "x" },
        { role: "system", content: "after assistant" },
        { role: "user", content: "last" },
      ],
    });
    const msgs = calls[0].body.messages;
    expect(msgs.some((m: any) => m.role === "system")).toBe(false);
    expect(msgs[0]).toEqual({ role: "user", content: [{ type: "text", text: "hi" }, { type: "text", text: REMINDER("before user") }] });
    expect(msgs[3]).toEqual({ role: "user", content: [{ type: "text", text: REMINDER("after assistant") }] });
  });

  it("an empty notice is dropped", async () => {
    const { p, calls } = anthropic();
    await p.complete({ model: "claude-opus-5-5", messages: [{ role: "user", content: "hi" }, { role: "system", content: "  " }] });
    expect(calls[0].body.messages).toEqual([{ role: "user", content: "hi" }]);
  });

  it("a model that refuses the system role is learned, and the request is resent with reminder text", async () => {
    const { p, calls } = anthropic((body) => body.messages.some((m: any) => m.role === "system")
      ? new Response(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "role 'system' is not supported on this model" } }), { status: 400 })
      : new Response(JSON.stringify(OK), { status: 200 }));
    await p.complete({ model: "claude-opus-5-5", messages: [{ role: "user", content: "hi" }, { role: "system", content: "note" }] });
    expect(calls).toHaveLength(2);
    expect(calls[1].body.messages).toEqual([{ role: "user", content: [{ type: "text", text: "hi" }, { type: "text", text: REMINDER("note") }] }]);
    // Learned for the model: the next request is right the first time.
    await p.complete({ model: "claude-opus-5-5", messages: [{ role: "user", content: "hi" }, { role: "system", content: "note" }] });
    expect(calls).toHaveLength(3);
  });
});

describe("Claude: thinking binding control", () => {
  it("adds its beta to a caller's own anthropic-beta header", async () => {
    const { p, calls } = anthropic(undefined, { defaultHeaders: { "anthropic-beta": "context-1m-2025-08-07" } });
    await p.complete({ model: "claude-sonnet-5-5", messages: [{ role: "user", content: "hi" }] });
    expect(calls[0].headers["anthropic-beta"]).toBe("context-1m-2025-08-07,thinking-binding-controls-2026-08-01");
  });

  it("is not sent with thinking off, nor on a model without it", async () => {
    const { p, calls } = anthropic();
    await p.complete({ model: "claude-sonnet-5-5", messages: [{ role: "user", content: "hi" }], reasoning: { effort: "none" } });
    await p.complete({ model: "claude-opus-5", messages: [{ role: "user", content: "hi" }], reasoning: { effort: "high" } });
    expect(calls[0].body.thinking?.block_binding).toBeUndefined();
    expect(calls[1].body.thinking?.block_binding).toBeUndefined();
    expect(calls[0].headers["anthropic-beta"]).toBeUndefined();
    expect(calls[1].headers["anthropic-beta"]).toBeUndefined();
  });

  it("a platform that refuses it is learned, and the request is resent without it", async () => {
    const { p, calls } = anthropic((body) => body.thinking?.block_binding
      ? new Response(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "thinking.block_binding: Extra inputs are not permitted" } }), { status: 400 })
      : new Response(JSON.stringify(OK), { status: 200 }));
    await p.complete({ model: "claude-sonnet-5-5", messages: [{ role: "user", content: "hi" }] });
    expect(calls).toHaveLength(2);
    expect(calls[1].body.thinking?.block_binding).toBeUndefined();
    expect(calls[1].headers["anthropic-beta"]).toBeUndefined();
  });

  it("parses the refusals it learns from", () => {
    const binding = parseModelError(JSON.stringify({ error: { message: "thinking.block_binding: Extra inputs are not permitted" } }));
    expect(binding?.kind).toBe("thinking_binding_unsupported");
    expect(patchFromParsedError(binding!)?.patch).toEqual({ messages: { thinkingBinding: false } });
    const system = parseModelError(JSON.stringify({ error: { message: "role 'system' is not supported on this model" } }));
    expect(system?.kind).toBe("mid_conversation_system_unsupported");
    expect(patchFromParsedError(system!)?.patch).toEqual({ messages: { midConversationSystem: false } });
  });
});

describe("Claude: tool_choice none", () => {
  it("keeps the tools in the request and tells the model not to call one", async () => {
    const { p, calls } = anthropic();
    await p.complete({ model: "claude-sonnet-4-5", messages: [{ role: "user", content: "hi" }], tools: [{ name: "search", description: "s", parameters: { type: "object", properties: {} } }], toolChoice: "none" });
    expect(calls[0].body.tool_choice).toEqual({ type: "none" });
    expect(calls[0].body.tools).toHaveLength(1);
  });
});

describe("Bedrock Converse and Gemini: reminder text at its place", () => {
  it("Bedrock joins it to the tool-result turn (the roles must alternate)", async () => {
    let body: any;
    const fetchImpl = (async (_u: unknown, init: any) => {
      body = JSON.parse(init.body);
      return new Response(JSON.stringify({ output: { message: { role: "assistant", content: [{ text: "ok" }] } }, stopReason: "end_turn", usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 } }), { status: 200 });
    }) as unknown as typeof fetch;
    const p = new BedrockProvider({ provider: "bedrock", region: "us-east-1", accessKeyId: "AK", secretAccessKey: "SK", fetch: fetchImpl, retry: { maxRetries: 0 } } as any);
    await p.complete({ model: "anthropic.claude-sonnet-5-5-v1:0", messages: [...toolRound, { role: "system", content: "note" }] });
    expect(body.system).toEqual([{ text: "rules" }]);
    const last = body.messages[body.messages.length - 1];
    expect(last.role).toBe("user");
    expect(last.content[0].toolResult).toBeDefined();
    expect(last.content[last.content.length - 1]).toEqual({ text: REMINDER("note") });
    expect(body.messages.map((m: any) => m.role)).toEqual(["user", "assistant", "user"]);
  });

  it("Gemini keeps systemInstruction to the leading prompt", async () => {
    let body: any;
    const fetchImpl = (async (_u: unknown, init: any) => {
      body = JSON.parse(init.body);
      return new Response(JSON.stringify({ candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }], usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 } }), { status: 200 });
    }) as unknown as typeof fetch;
    const p = new VertexProvider({ provider: "vertex", projectId: "proj", accessToken: "tok", fetch: fetchImpl, retry: { maxRetries: 0 } } as any);
    await p.complete({ model: "gemini-3-pro", messages: [{ role: "system", content: "rules" }, { role: "user", content: "hi" }, { role: "system", content: "note" }] });
    expect(JSON.stringify(body.systemInstruction)).toContain("rules");
    expect(JSON.stringify(body.systemInstruction)).not.toContain("note");
    expect(body.contents).toEqual([{ role: "user", parts: [{ text: "hi" }, { text: REMINDER("note") }] }]);
  });
});

describe("OpenAI-compatible strict templates: the leading system messages", () => {
  it("are sent as one system message (Qwen3.5 takes a system message only first)", () => {
    const shaped = shapeForStrictTemplates([
      { role: "system", content: "rules" },
      { role: "system", name: "memory_context", content: "memory" },
      { role: "user", content: "hi" },
    ]);
    expect(shaped).toEqual([{ role: "system", content: "rules\n\nmemory" }, { role: "user", content: "hi" }]);
  });

  it("text parts are kept in order", () => {
    const shaped = shapeForStrictTemplates([
      { role: "system", content: [{ type: "text", text: "rules" }] },
      { role: "system", content: "memory" },
      { role: "user", content: "hi" },
    ] as UnifiedMessage[]);
    expect(shaped[0]).toEqual({ role: "system", content: [{ type: "text", text: "rules" }, { type: "text", text: "\n\n" }, { type: "text", text: "memory" }] });
    expect(shaped).toHaveLength(2);
  });

  it("a single leading system message and a history without notices are returned as they are", () => {
    const messages: UnifiedMessage[] = [{ role: "system", content: "rules" }, { role: "user", content: "hi" }];
    expect(shapeForStrictTemplates(messages)).toBe(messages);
  });
});
