// ─── Unified LLM Provider Types ─────────────────────────────────────────────
// Provider-agnostic request/response contracts consumed by all native providers.
// Each provider converts these into its own wire format and maps back.

// ─── Messages ────────────────────────────────────────────────────────────────

import type { ModelRuleLearnedEvent } from "../models/adjust.js";
import type { ServerType } from "../models/serving.js";

export type MessageRole = "system" | "user" | "assistant" | "tool";

export type TextContent = {
  type: "text";
  text: string;
  /**
   * Explicit prompt-cache breakpoint on this text part (a 5-minute lifetime
   * unless `ttl: "1h"`). Sent as `cache_control` by the Anthropic provider
   * (Claude on Vertex included) and by the OpenAI-compatible provider
   * (OpenRouter and LiteLLM forward it to Claude and similar models; Chat
   * Completions only). Other providers ignore it: OpenAI and Azure never send
   * the field. On an agent's messages it is set on the part itself (`cacheControl`,
   * or Anthropic's `cache_control`); `fromNativeProvider` carries it through.
   */
  cacheControl?: { type: "ephemeral"; ttl?: "5m" | "1h" };
};

export type ImageContent = {
  type: "image";
  source:
    | { type: "base64"; mediaType: string; data: string }
    | { type: "url"; url: string; mediaType?: string };
};

/**
 * A document attachment (PDF, DOCX, CSV, …). Providers map this to their
 * native document blocks: Gemini `inlineData`/`fileData`, Anthropic
 * `document`, OpenAI Chat Completions `file` / Responses `input_file`,
 * Bedrock Converse `document`. Providers without document support degrade
 * to a text placeholder referencing the file name/URL.
 */
export type FileContent = {
  type: "file";
  source:
    | { type: "base64"; mediaType: string; data: string }
    | { type: "url"; url: string; mediaType?: string };
  /** Original file name, when known (required by some providers, e.g. Bedrock). */
  fileName?: string;
};

/**
 * An audio attachment. Gemini accepts it as `inlineData`/`fileData`; OpenAI
 * audio-capable models as `input_audio`. Providers without audio support
 * degrade to a text placeholder.
 */
export type AudioContent = {
  type: "audio";
  source:
    | { type: "base64"; mediaType: string; data: string }
    | { type: "url"; url: string; mediaType?: string };
};

export type ContentPart = TextContent | ImageContent | FileContent | AudioContent;

export type ToolCall = {
  id: string;
  name: string;
  arguments: string; // JSON string
  /** Gemini `thoughtSignature` attached to a functionCall part; must be echoed back on the next turn. */
  thoughtSignature?: string;
  /** True when `id` was made up by the adapter (the provider gave none), not supplied by the provider. */
  idSynthesized?: boolean;
  /** Position of the call within the assistant turn. Set on streamed deltas so a consumer can frame them (OpenAI `tool_calls[].index`). */
  index?: number;
};

/**
 * A provider-native reasoning/thinking block. Captured from the model response
 * and replayed verbatim on subsequent turns (required by Anthropic extended
 * thinking when tools are involved — the `signature` must round-trip intact).
 */
export type ReasoningBlock = {
  type: "thinking" | "redacted_thinking";
  /** Plain-text thinking content (absent for redacted blocks). */
  text?: string;
  /** Cryptographic signature Anthropic requires to be echoed back verbatim. */
  signature?: string;
  /** Opaque payload for redacted_thinking blocks. */
  data?: string;
};

/** Captured reasoning payload attached to assistant turns / responses. */
export type ReasoningPayload = {
  /** Verbatim provider blocks to replay on the next turn. */
  blocks?: ReasoningBlock[];
  /** Human-readable reasoning summary, when the provider exposes one. */
  summary?: string;
};

export type UnifiedMessage = {
  role: MessageRole;
  content: string | ContentPart[];
  name?: string;
  toolCalls?: ToolCall[];
  toolCallId?: string; // for tool result messages
  /**
   * Tool-role messages only: the tool result is an error. A provider with a
   * native error flag for tool results maps it; the others ignore it.
   */
  isError?: boolean;
  /** Native reasoning blocks to replay verbatim (Anthropic/Bedrock thinking). */
  reasoning?: ReasoningPayload;
};

// ─── Tool Definition ─────────────────────────────────────────────────────────

export type ToolDefinition = {
  name: string;
  description: string;
  parameters: Record<string, any>; // JSON Schema
  strict?: boolean;
};

// ─── Request ─────────────────────────────────────────────────────────────────

export type ChatCompletionRequest = {
  model: string;
  messages: UnifiedMessage[];
  temperature?: number;
  maxTokens?: number;
  topP?: number;
  stop?: string[];
  /** OpenAI-family only; other providers ignore it. */
  presencePenalty?: number;
  /** OpenAI-family only; other providers ignore it. */
  frequencyPenalty?: number;
  tools?: ToolDefinition[];
  toolChoice?: "auto" | "required" | "none" | { name: string };
  responseFormat?: {
    type: "json_schema" | "json_object" | "text";
    schema?: Record<string, any>;
    name?: string;
  };
  stream?: boolean;
  /**
   * Streaming only. `false` opts out of `stream_options.include_usage` on
   * OpenAI-shaped endpoints (some servers reject the option). Default true.
   */
  streamUsage?: boolean;
  /** OpenAI-family: deterministic sampling seed. Passed through. */
  seed?: number;
  /** OpenAI-family: number of choices. Pass-through only; only choice 0 is parsed. */
  n?: number;
  /** OpenAI-family: allow/forbid parallel tool calls. Passed through when set. */
  parallelToolCalls?: boolean;
  /** OpenAI-family: return token log probabilities. Passed through. */
  logprobs?: boolean;
  /** OpenAI-family: how many top log probabilities per token. Passed through. */
  topLogprobs?: number;
  // Provider-specific extras passed raw into the body (escape hatch)
  extra?: Record<string, any>;
  /**
   * What this call is for (`"summarization"`, `"reflection"`): the agent's own
   * side calls tag themselves through the invoke options and the adapter copies
   * the tag here. Providers ignore it and never put it on the wire; a host that
   * reads the request (cost attribution, routing) can use it.
   */
  purpose?: string;
  /**
   * Unified native-reasoning request config. Each provider maps this to its
   * own shape:
   *  - OpenAI o-series:   body.reasoning_effort = effort
   *  - OpenAI Responses:  body.reasoning = { effort }
   *  - Anthropic:         body.thinking  = { type: "enabled", budget_tokens }
   *  - Google / Vertex:   body.generationConfig.thinkingConfig = { thinkingBudget, includeThoughts }
   *
   * Providers silently ignore unsupported fields.
   */
  reasoning?: ReasoningRequestConfig;
  /**
   * Cancels the HTTP request (and an in-flight stream) when it aborts. The agent
   * loop sets it from the run's cancellation token / abort signal; a caller using
   * a provider directly can pass its own. It is never serialised into the body.
   */
  signal?: AbortSignal;
};

/**
 * `none` is OFF, and it is a value rather than the absence of one.
 *
 * On a thinking-by-default model — every Qwen3 under vLLM, gpt-5.1 and newer on
 * OpenAI — sending no reasoning field leaves the model thinking. So "do not
 * think" is an instruction that has to travel: `reasoning_effort:"none"` on
 * OpenAI, `thinkingBudget:0` on Gemini, and no thinking block at all on
 * Anthropic (where thinking is opt-in and the absence IS off). Omitting
 * `effort` still means "say nothing about reasoning", which is the different
 * and equally necessary state.
 *
 * `xhigh` / `max` are only accepted by some models. The SDK takes every ladder
 * value for every model and maps it to the nearest lower value that model's rule
 * accepts (see `mapReasoningEffort` and model-rules.json).
 */
export type ReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

export type ReasoningRequestConfig = {
  /** Qualitative effort hint (mapped per-provider). */
  effort?: ReasoningEffort;
  /** Explicit per-call token budget for reasoning/thinking. */
  budgetTokens?: number;
  /**
   * Gemini 3 style discrete thinking level (e.g. "low" | "high"). Sent as
   * `thinkingConfig.thinkingLevel` and replaces the derived `thinkingBudget`
   * (the API rejects both together). Ignored by other providers.
   */
  thinkingLevel?: string;
  /** Whether the provider should expose its reasoning/thought summary to the caller. Gemini: default false. Claude adaptive thinking (5.x): default summarized (`thinking.display = "summarized"`) unless this is `false`; never added when the caller passes an explicit `extra.thinking`. */
  includeThoughts?: boolean;
  /** Provider-specific passthrough merged on top of the mapped shape. */
  providerExtras?: Record<string, any>;
};

// ─── Token Usage ─────────────────────────────────────────────────────────────

/**
 * A provider's own usage counters, on the provider's NATIVE basis: Anthropic and
 * Bedrock `inputTokens` leave out the cache read + write, Vertex `outputTokens`
 * leaves out the reasoning; OpenAI-style providers are inclusive. `cachedInputTokens`
 * / `cachedWriteTokens` / `reasoningTokens` are 0 when the provider does not report
 * them (never an estimate). `fromNativeProvider` converts to the inclusive
 * `MessageUsage` (see `BaseProvider.usageBasis`). A streaming provider may yield
 * several usage chunks; each one is CUMULATIVE, so a consumer keeps the last.
 */
export type TokenUsage = {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  cachedInputTokens: number;
  cachedWriteTokens: number;
  cachedOutputTokens: number;
  reasoningTokens: number;
  /**
   * Whether the server reported a prompt count (`prompt_tokens` /
   * `input_tokens`, a finite number >= 0). Set by the OpenAI-shaped providers
   * (OpenAI, Azure, OpenAI-compatible); other providers leave it out. When it is
   * `false`, `inputTokens` is not a measurement: it is 0, or the cache read +
   * write alone when the server sent those. A host that bills on the prompt
   * should then use its own estimate. An explicit `0` counts as reported.
   */
  inputTokensReported?: boolean;
  /**
   * Whether the server reported a completion count (`completion_tokens` /
   * `output_tokens`, a finite number >= 0), as `inputTokensReported` does for
   * the prompt. Set by the OpenAI-shaped providers; other providers leave it
   * out. When it is `false`, `outputTokens` is 0 and not a measurement. A
   * reported `total_tokens` is kept as it came only when the cache counters
   * left the prompt unchanged; when they changed it (see `UsageCounting`), the
   * total is recomputed as prompt + completion and holds no completion. A host
   * can take `totalTokens - inputTokens` as the completion when it is above 0,
   * and bill its own estimate otherwise. An explicit `0` counts as reported.
   */
  outputTokensReported?: boolean;
};

/**
 * How an OpenAI-shaped server counts the prompt (`prompt_tokens` /
 * `input_tokens`) against its cache counters (cache read: `cached_tokens`,
 * `prompt_cache_hit_tokens`; cache write: `cache_write_tokens`,
 * `cache_creation_input_tokens`):
 *  - `"inclusive"`: the prompt already contains the cache read + write (OpenAI,
 *    Azure, OpenRouter, DeepSeek, Moonshot). The prompt is used as reported; it
 *    is only raised to read + write when it is smaller than them.
 *  - `"exclusive"`: the prompt leaves the cache out (an Anthropic-style usage
 *    forwarded by a proxy). Read + write are always added to it, and the total
 *    is recomputed as prompt + completion.
 *  - `"auto"` (default): the heuristic of 0.22 and earlier. The prompt is used
 *    as reported unless read + write exceed it, in which case they are added.
 *    An exclusive server whose cache is smaller than the uncached part is
 *    under-counted by it: declare `"exclusive"` for such a server.
 */
export type UsageCounting = "auto" | "inclusive" | "exclusive";

export function emptyUsage(): TokenUsage {
  return {
    inputTokens: 0,
    outputTokens: 0,
    totalTokens: 0,
    cachedInputTokens: 0,
    cachedWriteTokens: 0,
    cachedOutputTokens: 0,
    reasoningTokens: 0,
  };
}

// ─── Response ────────────────────────────────────────────────────────────────

export type FinishReason = "stop" | "tool_calls" | "length" | "content_filter" | "error";

export type ProviderResponseFields = {
  system_fingerprint?: string;
  service_tier?: string;
  annotations?: any[];
  refusal?: string | null;
  logprobs?: any;
  [key: string]: any;
};

export type ChatCompletionResponse = {
  id: string;
  model: string;
  content: string | null;
  toolCalls: ToolCall[];
  usage: TokenUsage;
  finishReason: FinishReason;
  /** The provider's own finish/stop reason string, unnormalised (e.g. "end_turn", "function_call"). */
  rawFinishReason?: string;
  /**
   * Provider response fields the unified shape has no slot for, kept when present:
   * `system_fingerprint`, `service_tier`, `annotations`, `refusal`, `logprobs`.
   */
  providerFields?: ProviderResponseFields;
  /** Native reasoning blocks + summary captured from the response, if any. */
  reasoning?: ReasoningPayload;
  raw: any; // Original provider response
};

// ─── Stream Chunk ────────────────────────────────────────────────────────────

export type ChatCompletionChunk = {
  id: string;
  model: string;
  delta: {
    content?: string;
    toolCalls?: Partial<ToolCall>[];
    /** Incremental reasoning text / signature deltas (Anthropic thinking). */
    reasoning?: ReasoningPayload;
  };
  usage?: TokenUsage;
  finishReason?: FinishReason;
  /** The provider's own finish reason string, unnormalised. Present on the chunk that carries it. */
  rawFinishReason?: string;
  /** See ChatCompletionResponse.providerFields; per-chunk (fingerprint, tier, delta refusal/annotations, logprobs). */
  providerFields?: ProviderResponseFields;
  /**
   * The provider is starting the answer over (for example a host that retries a
   * call cut off by its output limit inside one stream): `fromNativeProvider`
   * drops the text, tool calls, reasoning and finish reason gathered so far. Text
   * and reasoning deltas already yielded to the consumer cannot be taken back.
   * Usage is not reset: usage chunks are cumulative, the last one wins.
   */
  reset?: boolean;
};

// ─── Embeddings ──────────────────────────────────────────────────────────────

/** Why the text is being embedded; mapped to each provider's own task/input type. */
export type EmbeddingInputType =
  | "search_document"
  | "search_query"
  | "classification"
  | "clustering"
  | "semantic_similarity"
  | "question_answering"
  | "fact_verification"
  | "code_retrieval_query"
  | (string & {});

export type EmbeddingRequest = {
  /** Model id (OpenAI/compatible), deployment name (Azure), model id (Bedrock), model name (Vertex). */
  model: string;
  /** Texts to embed. One vector per entry, in the same order. */
  input: string[];
  /** Requested output dimensions, for models that support shortening (OpenAI v3, Titan v2, Cohere v4, Gemini). */
  dimensions?: number;
  /** OpenAI-shaped endpoints: wire encoding. Vectors are always returned as number[] either way. */
  encodingFormat?: "float" | "base64";
  /** Task hint (Cohere on Bedrock, Gemini on Vertex). Ignored by providers without one. */
  inputType?: EmbeddingInputType;
  /** Max texts per HTTP request. Defaults per provider (OpenAI 2048, Vertex 100, Gemini-embedding 1, Titan 1). */
  batchSize?: number;
  /** Provider-specific fields merged into each request body (escape hatch). */
  extra?: Record<string, any>;
  signal?: AbortSignal;
};

export type EmbeddingUsage = {
  inputTokens: number;
  totalTokens: number;
};

export type EmbeddingResponse = {
  model: string;
  /** One vector per input, in input order. */
  vectors: number[][];
  usage: EmbeddingUsage;
  /** Raw provider responses, one per HTTP request made. */
  raw: any[];
};

// ─── Provider Configs ────────────────────────────────────────────────────────

export type ProviderRetryConfig = {
  /** Maximum retries on 429/5xx (default 3). */
  maxRetries?: number;
  /** Initial delay between retries in ms (default 500, doubled each attempt). */
  baseDelayMs?: number;
  /** Hard cap on a single retry delay in ms (default 8000). */
  maxDelayMs?: number;
  /** Custom predicate to opt in/out of a specific retry. */
  shouldRetry?: (error: any, attempt: number) => boolean;
};

/** Transport options shared by every provider config. */
export type ProviderTransportConfig = {
  /**
   * Custom `fetch` used at EVERY HTTP call site of the provider (chat, stream,
   * Responses, token exchange). Lets a host inject an SSRF-safe or proxied
   * fetch. Defaults to the global `fetch`.
   */
  fetch?: typeof fetch;
  /**
   * Per-request timeout in ms, measured until the response headers arrive
   * (an established stream is not cut by it). Default: none.
   */
  timeoutMs?: number;
  /**
   * Called when a provider 400 taught the SDK something about a model that is
   * not in (or drifted from) model-rules.json — e.g. "drop temperature",
   * "max_tokens -> max_completion_tokens". The adjustment is already
   * remembered in-process; hosts can log or persist it.
   */
  onModelRuleLearned?: (event: ModelRuleLearnedEvent) => void;
};

export type OpenAIProviderConfig = ProviderTransportConfig & {
  /**
   * Which token-limit field to send: `max_tokens` or `max_completion_tokens`.
   * `auto` (default) uses `max_completion_tokens` for o-series / gpt-5 models
   * and `max_tokens` otherwise.
   */
  maxTokensParam?: "auto" | "max_tokens" | "max_completion_tokens";
  provider: "openai";
  apiKey: string;
  baseURL?: string;
  organization?: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  retry?: ProviderRetryConfig;
  /**
   * @deprecated Use `api: "chat" | "responses" | "auto"`. Kept as an alias:
   * `never` = chat, `always` = responses, `auto` = the name-based heuristic.
   * When `api` is also set, `api` wins.
   *
   * WHICH API a reasoning-carrying request is addressed to.
   *
   *  auto    (the default for OpenAI and Azure) route to the Responses API when
   *          the request carries `reasoning` AND the model name looks like an
   *          o-series/gpt-5 reasoning model.
   *  never   always Chat Completions. `reasoning` is still mapped, as
   *          `reasoning_effort` plus any `providerExtras`.
   *  always  always Responses, whatever the model is called.
   *
   * `auto` is a name-based guess, and it decides far more than where reasoning
   * goes: Responses is a different request shape (`input` not `messages`,
   * `text.format` not `response_format`, flat tool objects) and a different
   * response parse. A caller with its own measurements of the Chat Completions
   * body — a gateway, a proxy, an on-prem server that serves one and not the
   * other, or anything that has tuned `extra` — must be able to say so, rather
   * than discover that asking for less thinking silently changed the transport.
   *
   * Applies to any OpenAI-shaped endpoint, which is also why the guess is weak
   * where it matters most: a self-hosted model is named by whoever served it.
   */
  responsesApi?: "auto" | "never" | "always";
  /** @internal Set by OpenAICompatibleProvider: `auto` then means Chat Completions. */
  _autoMeansChat?: boolean;
  /**
   * Which upstream API requests are sent to. `"auto"` (default) keeps the
   * 0.11 behaviour of each class: OpenAI and Azure use Responses when the
   * request carries `reasoning` and the model name looks like an o-series /
   * gpt-5 model, otherwise Chat Completions; OpenAI-compatible always uses
   * Chat Completions (the model name is the server operator's). `"chat"` always
   * sends Chat Completions. `"responses"`
   * sends every request to the Responses API (`POST /responses`) and streams it
   * over real SSE (text, tool-call arguments and reasoning-summary deltas;
   * set `responsesStreaming: false` to get one non-streaming call instead).
   * Works on `OpenAIProvider`, `AzureProvider` and `OpenAICompatibleProvider`.
   * When set, it wins over the deprecated `responsesApi`.
   */
  api?: "chat" | "responses" | "auto";
  /**
   * Models that go to the Responses API, named explicitly. Opt-in; unset by
   * default.
   *
   * A string matches the request's model (or `defaultModel`) exactly; a RegExp
   * is tested against it. A match routes the request to Responses whether or
   * not it carries `reasoning` — the case this exists for is a model that
   * reasons by default and rejects function tools on Chat Completions, where
   * sending no reasoning field does not help. `responsesApi: "never"` still
   * wins; under `"always"` the routing is unchanged.
   *
   * Requests for a matched model also get, on the Responses body only:
   *  - Chat Completions spellings arriving through `extra`, which /responses
   *    rejects with a 400, re-spelled with their values unchanged:
   *    `reasoning_effort` → `reasoning.effort` (a request `reasoning` effort
   *    still wins), `max_tokens` / `max_completion_tokens` →
   *    `max_output_tokens`, `response_format` → `text.format`, and
   *    `stream_options.include_usage` dropped.
   *  - real SSE streaming, when `responsesStreaming` is also true.
   *
   * Honoured by `OpenAIProvider`, `AzureProvider` and
   * `OpenAICompatibleProvider` alike.
   */
  responsesApiModels?: Array<string | RegExp>;
  /**
   * Stream Responses API output as it arrives (text, tool-call argument and
   * reasoning-summary deltas) for `api: "responses"` and for models in
   * `responsesApiModels`. Default true with `api: "responses"`, false
   * otherwise (one non-streaming Responses call emitted as a single chunk).
   * Has no effect on Chat Completions requests.
   */
  responsesStreaming?: boolean;
  /**
   * How the server's usage counts the prompt against the cache counters, for
   * Chat Completions and Responses alike. Default `"auto"`. See
   * {@link UsageCounting}.
   */
  usageCounting?: UsageCounting;
};

/** Prompt caching options shared by the Anthropic, Bedrock, Vertex (Claude models) and OpenAI-compatible providers. */
export type PromptCachingConfig = {
  /** Turns caching on. Off (or omitted) sends no cache markers. */
  enabled: boolean;
  /**
   * `"auto"` (default): cache the static prefix (system + tools) AND the moving
   * conversation tail (Anthropic: top-level automatic `cache_control`; Bedrock:
   * a `cachePoint` after the last user message; OpenAI-compatible: the last text
   * part of the last user or tool message). `"static"`: system (+ tools) only.
   */
  strategy?: "auto" | "static";
  /** Cache lifetime: `"5m"` (default) or `"1h"`. Bedrock Nova is always 5 minutes. */
  ttl?: "5m" | "1h";
};

export type AnthropicProviderConfig = ProviderTransportConfig & {
  provider: "anthropic";
  apiKey: string;
  baseURL?: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  anthropicVersion?: string;
  retry?: ProviderRetryConfig;
  /**
   * Prompt caching configuration. When enabled, places explicit cache_control
   * breakpoints on the system prompt and the final tool definition (the static
   * prefix) and, with the default `strategy: "auto"`, also sets the top-level
   * automatic `cache_control` so the breakpoint follows the conversation tail.
   * See {@link PromptCachingConfig}.
   */
  prompt_caching?: PromptCachingConfig;
  /**
   * Thinking request shape. `auto` (default) picks per model id: Claude 5.x
   * and newer use `thinking:{type:"adaptive"}` + `output_config.effort`, older
   * models use `thinking:{type:"enabled", budget_tokens}`. Force one with
   * `adaptive` / `budget`. On the specific 400 for the wrong shape the
   * provider retries once with the other form.
   */
  thinkingMode?: "auto" | "adaptive" | "budget";
};

export type AzureProviderConfig = ProviderTransportConfig & {
  provider: "azure";
  retry?: ProviderRetryConfig;
  /** See OpenAIProviderConfig.maxTokensParam. */
  maxTokensParam?: "auto" | "max_tokens" | "max_completion_tokens";
  apiKey: string;
  endpoint: string; // e.g. https://my-resource.openai.azure.com
  apiVersion?: string;
  deploymentName?: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  /** See OpenAIProviderConfig.api. Default "auto". */
  api?: "chat" | "responses" | "auto";
  /** @deprecated Use `api`. */
  responsesApi?: "auto" | "never" | "always";
  responsesApiModels?: Array<string | RegExp>;
  responsesStreaming?: boolean;
  /** See OpenAIProviderConfig.usageCounting. Default "auto". */
  usageCounting?: UsageCounting;
};

export type OpenAICompatibleProviderConfig = ProviderTransportConfig & {
  provider: "openai-compatible";
  organization?: string;
  retry?: ProviderRetryConfig;
  /** @deprecated Use `api`. Default: see `api`. */
  responsesApi?: "auto" | "never" | "always";
  /** See OpenAIProviderConfig.api. Default "auto". */
  api?: "chat" | "responses" | "auto";
  responsesApiModels?: Array<string | RegExp>;
  responsesStreaming?: boolean;
  /** See OpenAIProviderConfig.maxTokensParam. Compatible servers default to `auto`. */
  maxTokensParam?: "auto" | "max_tokens" | "max_completion_tokens";
  /**
   * See OpenAIProviderConfig.usageCounting. Default "auto". A proxy that
   * forwards Anthropic-style usage (cache left out of `prompt_tokens`) should
   * be declared `"exclusive"`.
   */
  usageCounting?: UsageCounting;
  apiKey: string;
  baseURL: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  /**
   * Explicit prompt caching through servers that route to Claude and similar
   * models (OpenRouter, LiteLLM): places `cache_control` markers on Chat
   * Completions text parts. Off unless `enabled: true`.
   *
   *  - `strategy: "static"`: the end of the system prompt (leading system
   *    messages; sent as a text part).
   *  - `strategy: "auto"` (default): that, plus the last text part of the last
   *    user or tool message.
   *  - `ttl`: `"5m"` (default, the field is omitted) or `"1h"`.
   *
   * At most 4 markers go out in total, counting the `cacheControl` the caller
   * set on its own text parts (those are always kept and sent, with or without
   * this option). A plain string message becomes one text part only when a
   * marker is added to it. Not sent to a server that rejects `cache_control`:
   * leave this off for those. Ignored on the Responses API.
   */
  prompt_caching?: PromptCachingConfig;
  /**
   * Send the reasoning text of assistant messages back as `reasoning_content`
   * (the DeepSeek spelling), for servers whose thinking mode requires it to be
   * echoed in a tool loop. Default false. See the `reasoning_content` handling
   * in the server's own documentation before enabling it.
   */
  replayReasoningContent?: boolean;
  /**
   * Send a system message that comes after the conversation began (memory,
   * plugin context, a reflection note the agent adds) as a `system` message at
   * its place. Default false: it is sent as `<system-reminder>` user text at the
   * same place, and adjoining user messages are joined, because many chat
   * templates refuse a system message anywhere but first (Qwen3.5+: "System
   * message must be at the beginning") or require user and assistant to
   * alternate. Either way it is never moved to the top: that would change the
   * start of every later request and lose the server's prompt cache. The leading
   * system prompt is always sent as it is.
   */
  midConversationSystem?: boolean;
  /**
   * What answers `baseURL`. It decides how the request's `reasoning` is sent to a
   * model whose reasoning profile is known (model-rules.json
   * `reasoningProfiles`: hybrid Qwen3, Qwen3 Instruct/Coder/Thinking-2507, QwQ,
   * DeepSeek-R1, gpt-oss), on Chat Completions:
   *
   *  - `mlx`, `vllm`, `sglang`, `llamacpp`: a hybrid model is switched by its chat
   *    template, `chat_template_kwargs.enable_thinking` (no `reasoning_effort`);
   *    gpt-oss on `mlx` / `llamacpp` gets `chat_template_kwargs.reasoning_effort`.
   *    The blank line the template leaves before the answer, once the server has
   *    split the reasoning out, is removed (line breaks only, never indentation;
   *    Chat Completions only).
   *  - `dashscope`: a top-level `enable_thinking`.
   *  - `openrouter`: the `reasoning` object (`{ enabled: false }`, `{ effort }`).
   *  - `generic` (default), `openai`, `ollama`, `lmstudio`: `reasoning_effort`,
   *    as without this option.
   *
   * On the servers above, a model that always or never thinks is sent no
   * reasoning field. A caller's `chat_template_kwargs` (or `reasoning`) in
   * `extra` is merged one level deep; the resolved reasoning wins for its own
   * key. Unset reasoning sends nothing new. A model without a profile, and the
   * Responses API, keep the default mapping. Unset or `generic`: the request is
   * exactly what it was before this option existed.
   */
  serverType?: ServerType;
};

export type BedrockProviderConfig = ProviderTransportConfig & {
  provider: "bedrock";
  region: string;
  /** Thinking request shape for Claude models: `auto` (by model id), `adaptive` or `budget`. */
  thinkingMode?: "auto" | "adaptive" | "budget";
  accessKeyId?: string;
  secretAccessKey?: string;
  sessionToken?: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  retry?: ProviderRetryConfig;
  /**
   * Insert Bedrock Converse `cachePoint` blocks at the end of the system
   * prompt and tools list and, with the default `strategy: "auto"`, at the end
   * of the last user message. Applies to Claude and Amazon Nova (Nova: no tools
   * checkpoint, 5-minute only); models of families without explicit caching get
   * no checkpoints. See {@link PromptCachingConfig}.
   */
  prompt_caching?: PromptCachingConfig;
};

export type VertexProviderConfig = ProviderTransportConfig & {
  provider: "vertex";
  projectId: string;
  location?: string;
  accessToken?: string;
  serviceAccountJson?: string | Record<string, any>;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  /** Retry policy for 429/5xx (default 3 retries, exponential backoff). */
  retry?: ProviderRetryConfig;
  /**
   * Prompt caching for Claude models served by Vertex (ignored for Gemini): the
   * same shape and meaning as on `AnthropicProviderConfig.prompt_caching`. Off
   * unless `enabled: true`. See {@link PromptCachingConfig}.
   */
  prompt_caching?: PromptCachingConfig;
  /**
   * Thinking request shape for Claude models on Vertex (ignored for Gemini):
   * `auto` (default, by model id), `adaptive` or `budget`, as on
   * `AnthropicProviderConfig.thinkingMode`. Spelled out here because
   * `utils/reasoning.ts`, which owns `ThinkingMode`, imports from this file.
   */
  thinkingMode?: "auto" | "adaptive" | "budget";
};

export type JevProviderConfig = ProviderTransportConfig & {
  provider: "jev";
  apiKey: string;
  /** Defaults to https://api.typesafe.ai. */
  baseURL?: string;
  defaultModel?: string;
  defaultHeaders?: Record<string, string>;
  retry?: ProviderRetryConfig;
};

export type ProviderConfig =
  | OpenAIProviderConfig
  | AnthropicProviderConfig
  | AzureProviderConfig
  | OpenAICompatibleProviderConfig
  | BedrockProviderConfig
  | VertexProviderConfig
  | JevProviderConfig;

export type ProviderType = ProviderConfig["provider"];

// ─── Provider Error ──────────────────────────────────────────────────────────

export class ProviderError extends Error {
  constructor(
    message: string,
    public readonly provider: string,
    public readonly statusCode?: number,
    public readonly responseBody?: any,
  ) {
    super(message);
    this.name = "ProviderError";
  }
}
