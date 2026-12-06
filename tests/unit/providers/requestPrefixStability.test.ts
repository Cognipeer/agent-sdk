/**
 * The requests one conversation sends must only ever grow at the end.
 *
 * A provider caches a request by its prefix (tools, system, then messages), and
 * Claude binds every signed thinking block to the exact conversation before it.
 * Anything the agent writes into the head (a memory block, a summary, a plugin
 * note, a language reminder) or moves around between calls makes the cache miss
 * from that point and, on Claude 5.5 / Fable 5.1+, makes every later thinking
 * block fail its check ("bound to a different conversation").
 *
 * These tests run a real smart agent (tool loop, summarization, a plugin that
 * adds context) against a fake Messages API that enforces what the real one
 * does: where a `role: "system"` entry may stand, and the thinking binding
 * (a replayed block whose conversation before it changed is dropped under
 * `drop_block`, a 400 otherwise).
 */
import { describe, it, expect } from "vitest";
import { z } from "zod";
import { createSmartAgent, createTool, fromNativeProvider } from "../../../src/index.js";
import { languageGuard } from "../../../src/plugins/index.js";
import { AnthropicProvider } from "../../../src/providers/anthropic.js";
import { OpenAICompatibleProvider } from "../../../src/providers/openaiCompatible.js";

// ─── helpers ─────────────────────────────────────────────────────────────────

function stripCacheControl(value: any): any {
  if (Array.isArray(value)) return value.map(stripCacheControl);
  if (value && typeof value === "object") {
    const out: Record<string, any> = {};
    for (const [key, inner] of Object.entries(value)) {
      if (key === "cache_control") continue;
      out[key] = stripCacheControl(inner);
    }
    return out;
  }
  return value;
}

/** A message as the API reads it: string content is one text block. */
function canonical(message: any): any {
  const content = typeof message.content === "string" ? [{ type: "text", text: message.content }] : message.content;
  return stripCacheControl({ role: message.role, content });
}

function prefixKey(body: any, upTo: number): string {
  return JSON.stringify({
    system: stripCacheControl(body.system ?? null),
    tools: stripCacheControl(body.tools ?? null),
    messages: body.messages.slice(0, upTo).map(canonical),
  });
}

const FORK_MARK = "about to be condensed";
const TRANSCRIPT_MARK = "summarizes conversation history efficiently";

function textOf(body: any): string {
  return JSON.stringify(body.messages?.[body.messages.length - 1] ?? "");
}
const isFork = (body: any) => textOf(body).includes(FORK_MARK);
const isTranscriptSummary = (body: any) => JSON.stringify(body.system ?? "").includes(TRANSCRIPT_MARK);
const isAgentCall = (body: any) => !isFork(body) && !isTranscriptSummary(body);

const SUMMARY = JSON.stringify({
  user_directives: [],
  stable_facts: [{ key: "docs", value: "a, b and c were looked up", confidence: 0.9 }],
  active_goals: ["answer about a, b and c"],
  open_questions: [],
  discarded_obsolete: [],
  rawSummary: "The user asked for documents a, b and c; all three were fetched.",
});

/**
 * A fake Messages API. Every reply carries a signed thinking block bound to the
 * request it answered; `enforceBinding` checks replayed blocks the way Claude
 * 5.5 does.
 */
function fakeMessagesApi(opts: { enforceBinding: boolean; midConversationSystem: boolean }) {
  const bodies: any[] = [];
  const headers: Array<Record<string, string>> = [];
  const bound = new Map<string, string>();
  const drops: number[] = [];
  const violations: string[] = [];
  let agentCalls = 0;
  let signatures = 0;

  const fail = (message: string) => new Response(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message } }), { status: 400 });

  const fetchImpl = (async (_url: unknown, init: any) => {
    const body = JSON.parse(init.body);
    bodies.push(body);
    headers.push({ ...(init.headers ?? {}) });

    // Placement rules of the real API.
    const msgs: any[] = body.messages;
    if (msgs[0]?.role !== "user") violations.push(`first message is ${msgs[0]?.role}`);
    msgs.forEach((m, i) => {
      if (m.role !== "system") return;
      if (!opts.midConversationSystem) violations.push(`system entry at ${i} on a model without them`);
      if (msgs[i - 1]?.role !== "user") violations.push(`system entry at ${i} does not follow a user turn`);
      if (i < msgs.length - 1 && msgs[i + 1].role !== "assistant") violations.push(`system entry at ${i} is followed by ${msgs[i + 1].role}`);
    });
    if (violations.length) return fail(violations.join("; "));

    // The thinking binding.
    let dropped = 0;
    if (opts.enforceBinding) {
      msgs.forEach((m, i) => {
        if (m.role !== "assistant" || !Array.isArray(m.content)) return;
        for (const block of m.content) {
          if (block.type !== "thinking") continue;
          const key = bound.get(block.signature);
          if (key !== undefined && key !== prefixKey(body, i)) dropped += 1;
        }
      });
      if (dropped > 0 && body.thinking?.block_binding?.prefix_mismatch_behavior !== "drop_block") {
        return fail("messages: thinking block is bound to a different conversation");
      }
    }
    drops.push(dropped);

    const signature = `sig_${signatures++}`;
    bound.set(signature, prefixKey(body, msgs.length));
    const thinking = { type: "thinking", thinking: "planning", signature };
    const usage = { input_tokens: 100, output_tokens: 10, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
    const reply = (content: any[], stop: string) =>
      new Response(JSON.stringify({ id: `msg_${bodies.length}`, type: "message", role: "assistant", model: body.model, content, stop_reason: stop, usage }), { status: 200 });

    if (isFork(body) || isTranscriptSummary(body)) return reply([thinking, { type: "text", text: SUMMARY }], "end_turn");

    agentCalls += 1;
    const q = ["a", "b", "c"][agentCalls - 1];
    if (q && !JSON.stringify(msgs).includes("Thanks")) {
      return reply([thinking, { type: "tool_use", id: `toolu_${q}`, name: "lookup", input: { q } }], "tool_use");
    }
    return reply([thinking, { type: "text", text: "Hepsi hazır: a, b ve c." }], "end_turn");
  }) as unknown as typeof fetch;

  return { fetchImpl, bodies, headers, drops, violations };
}

const lookup = createTool({
  name: "lookup",
  description: "Fetch a document by name.",
  schema: z.object({ q: z.string() }),
  func: async ({ q }: { q: string }) => `DOC_${q.toUpperCase()}\n${"Archived payload line. ".repeat(120)}`,
});

async function runConversation(model: string, api: ReturnType<typeof fakeMessagesApi>) {
  const provider = new AnthropicProvider({ provider: "anthropic", apiKey: "k", fetch: api.fetchImpl, retry: { maxRetries: 0 }, prompt_caching: { enabled: true } } as any);
  const agent = createSmartAgent({
    name: "PrefixAgent",
    model: fromNativeProvider(provider, { model }),
    systemPrompt: "You are a research agent.",
    tools: [lookup],
    plugins: [languageGuard({ language: "tr" })],
    summarization: { enable: true, maxTokens: 900, summaryPromptMaxTokens: 4000 },
    limits: { maxToolCalls: 6 },
  } as any);
  const first = await agent.invoke({ messages: [{ role: "user", content: "Look up a, b and c, then answer." }] } as any);
  const second = await agent.invoke({ messages: [...(first.messages as any[]), { role: "user", content: "Thanks. And now?" }] } as any);
  return { first, second };
}

/** Block-level prefix: every message of `a` but its last is in `b` unchanged; the last may have grown at its end. */
function extendsRequest(a: any, b: any): string | undefined {
  const left = a.messages.map(canonical);
  const right = b.messages.map(canonical);
  if (right.length < left.length) return `shrank from ${left.length} to ${right.length} messages`;
  for (let i = 0; i < left.length; i += 1) {
    const x = left[i];
    const y = right[i];
    if (x.role !== y.role) return `message ${i} changed role`;
    const last = i === left.length - 1;
    const head = last ? y.content.slice(0, x.content.length) : y.content;
    if (JSON.stringify(head) !== JSON.stringify(x.content)) return `message ${i} changed`;
  }
  return undefined;
}

// ─── Claude ──────────────────────────────────────────────────────────────────

describe.each([
  { model: "claude-opus-5-5", enforceBinding: true, midConversationSystem: true },
  { model: "claude-sonnet-4-5", enforceBinding: false, midConversationSystem: false },
])("a conversation on $model", ({ model, enforceBinding, midConversationSystem }) => {
  it("never moves the head, and between compactions every request extends the previous one", async () => {
    const api = fakeMessagesApi({ enforceBinding, midConversationSystem });
    const { first, second } = await runConversation(model, api);

    expect(api.violations).toEqual([]);
    expect(String(second.content)).toContain("Hepsi hazır");
    const agentBodies = api.bodies.filter(isAgentCall);
    expect(agentBodies.length).toBeGreaterThanOrEqual(5);

    // The head never changes: system and the thinking setting are the same on every call.
    const head = (b: any) => JSON.stringify(stripCacheControl({ system: b.system, thinking: b.thinking ?? null }));
    for (const body of agentBodies) expect(head(body)).toBe(head(agentBodies[0]));
    // The tools change at most once, and only by the recovery tool joining at the
    // first compaction (it is offered once a reduced tool result exists).
    const toolNames = agentBodies.map((b) => (b.tools ?? []).map((t: any) => t.name).join(","));
    const distinct = [...new Set(toolNames)];
    expect(distinct.length).toBeLessThanOrEqual(2);
    if (distinct.length === 2) expect(distinct[1]).toBe(`${distinct[0]},get_tool_response`);
    expect(toolNames.findIndex((names) => names === distinct[distinct.length - 1])).toBe(toolNames.lastIndexOf(distinct[0]) + 1);
    // The system prompt holds no per-turn block (summary, memory, plugin context).
    expect(JSON.stringify(agentBodies[0].system)).not.toMatch(/context_summary|Turkish|memory/i);

    // Between compactions a request only grows at its end.
    let compactions = 0;
    for (let i = 1; i < agentBodies.length; i += 1) {
      const broken = extendsRequest(agentBodies[i - 1], agentBodies[i]);
      if (broken === undefined) continue;
      compactions += 1;
      // A compaction changes the transcript once: the summary is a user message, never system.
      const summary = agentBodies[i].messages.find((m: any) => JSON.stringify(m).includes("<context_summary>"));
      expect(summary?.role, broken).toBe("user");
    }
    expect(compactions).toBeGreaterThanOrEqual(1);
    expect(compactions).toBeLessThanOrEqual(3);
    expect((first.state as any)?.summaries?.length ?? 0).toBeGreaterThanOrEqual(1);

    // The language reminder is in the transcript once per user turn, at its place.
    const last = agentBodies[agentBodies.length - 1];
    const reminders = JSON.stringify(last.messages).match(/Turkish \(tr\)/g) ?? [];
    expect(reminders.length).toBe(2);
    if (midConversationSystem) {
      expect(last.messages.some((m: any) => m.role === "system")).toBe(true);
    } else {
      expect(last.messages.some((m: any) => m.role === "system")).toBe(false);
      expect(JSON.stringify(last.messages)).toContain("<system-reminder>");
    }
  });

  it("asks for the summary as a continuation of the agent's own request", async () => {
    const api = fakeMessagesApi({ enforceBinding, midConversationSystem });
    await runConversation(model, api);

    const forkIndex = api.bodies.findIndex(isFork);
    expect(forkIndex).toBeGreaterThan(0);
    expect(api.bodies.some(isTranscriptSummary)).toBe(false);
    const fork = api.bodies[forkIndex];
    const before = api.bodies.slice(0, forkIndex).filter(isAgentCall).pop();
    // Same head, same tool_choice and thinking: the cached prefix is the agent's own.
    expect(JSON.stringify(stripCacheControl({ s: fork.system, t: fork.tools, c: fork.tool_choice ?? null, k: fork.thinking ?? null })))
      .toBe(JSON.stringify(stripCacheControl({ s: before.system, t: before.tools, c: before.tool_choice ?? null, k: before.thinking ?? null })));
    expect(extendsRequest(before, fork)).toBeUndefined();
  });

  if (enforceBinding) {
    it("sends drop_block with its beta header, and no replayed block ever fails its binding", async () => {
      const api = fakeMessagesApi({ enforceBinding, midConversationSystem });
      await runConversation(model, api);

      for (const body of api.bodies) expect(body.thinking?.block_binding).toEqual({ prefix_mismatch_behavior: "drop_block" });
      for (const h of api.headers) expect(h["anthropic-beta"]).toContain("thinking-binding-controls-2026-08-01");
      // Every block the agent replays is still bound to the conversation before it:
      // the compaction took out every block it invalidated, and nothing else moves.
      expect(api.drops.every((count) => count === 0), `drops per request: ${api.drops.join(",")}`).toBe(true);
    });
  }
});

// ─── Without drop_block: the refusal is retried once without thinking ────────

describe("a binding refusal", () => {
  it("retries once with no thinking, and the next request does not replay the refused blocks", async () => {
    const bodies: any[] = [];
    let n = 0;
    const fetchImpl = (async (_url: unknown, init: any) => {
      const body = JSON.parse(init.body);
      bodies.push(body);
      n += 1;
      const replayed = JSON.stringify(body.messages).includes("\"sig_old\"");
      if (replayed) {
        return new Response(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "messages.1.content.0: thinking block is bound to a different conversation" } }), { status: 400 });
      }
      return new Response(JSON.stringify({ id: `m${n}`, type: "message", role: "assistant", model: "claude-sonnet-4-5", content: [{ type: "text", text: "ok" }], stop_reason: "end_turn", usage: { input_tokens: 1, output_tokens: 1 } }), { status: 200 });
    }) as unknown as typeof fetch;
    const provider = new AnthropicProvider({ provider: "anthropic", apiKey: "k", fetch: fetchImpl, retry: { maxRetries: 0 } });
    const history: any[] = [
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello", reasoning: { blocks: [{ type: "thinking", text: "t", signature: "sig_old" }] } },
      { role: "user", content: "again" },
    ];

    await provider.complete({ model: "claude-sonnet-4-5", messages: history });
    expect(bodies).toHaveLength(2);
    expect(JSON.stringify(bodies[1].messages)).not.toContain("sig_old");

    await provider.complete({ model: "claude-sonnet-4-5", messages: [...history, { role: "assistant", content: "ok" }, { role: "user", content: "third" }] });
    // One request: the refused block is no longer sent.
    expect(bodies).toHaveLength(3);
    expect(JSON.stringify(bodies[2].messages)).not.toContain("sig_old");
  });
});

// ─── A strict open-weight chat template ──────────────────────────────────────

describe("an OpenAI-compatible server with a strict chat template", () => {
  it("never gets a system message after the first, through a run with summaries and plugin context", async () => {
    const bodies: any[] = [];
    let agentCalls = 0;
    const fetchImpl = (async (_url: unknown, init: any) => {
      const body = JSON.parse(init.body);
      bodies.push(body);
      const firstNonSystem = body.messages.findIndex((m: any) => m.role !== "system");
      const late = body.messages.slice(firstNonSystem).some((m: any) => m.role === "system");
      if (late) return new Response(JSON.stringify({ error: { message: "System message must be at the beginning." } }), { status: 400 });
      const isSummary = JSON.stringify(body.messages).includes(FORK_MARK) || JSON.stringify(body.messages).includes(TRANSCRIPT_MARK);
      let message: any;
      if (isSummary) {
        message = { role: "assistant", content: SUMMARY };
      } else {
        agentCalls += 1;
        const q = ["a", "b", "c"][agentCalls - 1];
        message = q
          ? { role: "assistant", content: null, tool_calls: [{ id: `call_${q}`, type: "function", function: { name: "lookup", arguments: JSON.stringify({ q }) } }] }
          : { role: "assistant", content: "Hepsi hazır." };
      }
      return new Response(JSON.stringify({ id: "c", object: "chat.completion", model: "qwen3.5", choices: [{ index: 0, message, finish_reason: message.tool_calls ? "tool_calls" : "stop" }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } }), { status: 200 });
    }) as unknown as typeof fetch;
    const provider = new OpenAICompatibleProvider({ provider: "openai-compatible", apiKey: "k", baseURL: "http://device/v1", fetch: fetchImpl, retry: { maxRetries: 0 } });
    const agent = createSmartAgent({
      name: "DeviceAgent",
      model: fromNativeProvider(provider, { model: "qwen3.5" }),
      systemPrompt: "You are a research agent.",
      tools: [lookup],
      plugins: [languageGuard({ language: "tr" })],
      summarization: { enable: true, maxTokens: 900, summaryPromptMaxTokens: 4000 },
      limits: { maxToolCalls: 6 },
    } as any);

    const result = await agent.invoke({ messages: [{ role: "user", content: "Look up a, b and c, then answer." }] } as any);

    expect(String(result.content)).toContain("Hepsi hazır");
    expect(bodies.length).toBeGreaterThanOrEqual(4);
    // The language reminder reached the model, on the user side.
    expect(JSON.stringify(bodies[0].messages)).toContain("<system-reminder>");
  });
});
