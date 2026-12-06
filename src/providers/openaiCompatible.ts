// OpenAI-compatible API provider.
// Works with any API that implements the OpenAI Chat Completions spec
// (e.g. Ollama, Together, Groq, Fireworks, vLLM, LiteLLM, etc.)

import { OpenAIProvider } from "./openai.js";
import type {
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionResponse,
  OpenAICompatibleProviderConfig,
  PromptCachingConfig,
  ProviderType,
  TextContent,
  UnifiedMessage,
} from "./types.js";
import type { ResolvedModelRule, RulePatch } from "../models/rules.js";
import { leavesReasoningSeparator, normalizeServerType, planServingReasoning, type ServerType } from "../models/serving.js";
import { stripAnswerSeparator, stripStreamSeparator } from "./utils/reasoningSeparator.js";
import { inlineSystemNotices, mergeConsecutiveUserMessages, mergeLeadingSystemMessages, splitLeadingSystem } from "./utils/systemNotices.js";

/** Anthropic allows 4 cache breakpoints per request; OpenRouter and LiteLLM forward the same limit. */
const MAX_CACHE_MARKERS = 4;

type CacheControl = NonNullable<TextContent["cacheControl"]>;

/** The `cache_control` object as it goes on the wire: `ttl` only when it is not the 5-minute default. */
function wireCacheControl(cc: CacheControl): Record<string, string> {
  return cc.ttl && cc.ttl !== "5m" ? { type: cc.type, ttl: cc.ttl } : { type: cc.type };
}

function countMarkers(messages: UnifiedMessage[]): number {
  let n = 0;
  for (const m of messages) {
    if (!Array.isArray(m.content)) continue;
    for (const part of m.content) if (part.type === "text" && part.cacheControl) n++;
  }
  return n;
}

/**
 * Returns a copy of `m` whose last non-empty text part carries `mark`, or
 * undefined when there is nothing to mark (no text, or that part already has a
 * marker of the caller's own). A plain string becomes one text part here and
 * only here. Never mutates `m`.
 */
function markLastText(m: UnifiedMessage, mark: CacheControl): UnifiedMessage | undefined {
  if (typeof m.content === "string") {
    return m.content.trim() ? { ...m, content: [{ type: "text", text: m.content, cacheControl: mark }] } : undefined;
  }
  if (!Array.isArray(m.content)) return undefined;
  for (let i = m.content.length - 1; i >= 0; i--) {
    const part = m.content[i];
    if (part.type !== "text" || !part.text.trim()) continue;
    if (part.cacheControl) return undefined;
    const content = m.content.slice();
    content[i] = { ...part, cacheControl: mark };
    return { ...m, content };
  }
  return undefined;
}

/**
 * Adds the provider's own cache markers to a copy of `messages`: the end of the
 * leading system prompt (`static` and `auto`) and, for `auto`, the last text
 * part of the last USER message (OpenRouter and LiteLLM document `cache_control`
 * on system and user text parts only, so a tool result at the tail is never
 * marked; the marker then stays on the user turn that opened the tool loop).
 * At most {@link MAX_CACHE_MARKERS} markers in total, the caller's own included;
 * the caller's are never removed.
 */
export function applyCacheMarkers(
  messages: UnifiedMessage[],
  caching: { strategy: "auto" | "static"; ttl: "5m" | "1h" },
): UnifiedMessage[] {
  const mark: CacheControl = caching.ttl === "1h" ? { type: "ephemeral", ttl: "1h" } : { type: "ephemeral" };
  let room = MAX_CACHE_MARKERS - countMarkers(messages);
  if (room <= 0) return messages;
  const out = messages.slice();

  // The static prefix: the last of the leading system messages.
  let lastSystem = -1;
  while (lastSystem + 1 < out.length && out[lastSystem + 1].role === "system") lastSystem++;
  if (lastSystem >= 0) {
    const marked = markLastText(out[lastSystem], mark);
    if (marked) {
      out[lastSystem] = marked;
      room--;
    }
  }

  if (caching.strategy === "auto" && room > 0) {
    for (let i = out.length - 1; i >= 0; i--) {
      if (out[i].role !== "user") continue;
      const marked = markLastText(out[i], mark);
      if (marked) out[i] = marked;
      break;
    }
  }
  return out;
}

/**
 * The messages as a strict chat template takes them: the leading system
 * messages as one system message (Qwen3.5+ takes a system message only as the
 * very first message), every later system message as `<system-reminder>` user
 * text at its place, adjoining user messages joined (templates such as Qwen3.5+
 * answer "System message must be at the beginning", others require user and
 * assistant to alternate). The same history always gives the same messages.
 */
export function shapeForStrictTemplates(messages: UnifiedMessage[]): UnifiedMessage[] {
  const { leading, rest } = splitLeadingSystem(messages);
  const head = mergeLeadingSystemMessages(leading);
  const shaped = mergeConsecutiveUserMessages(inlineSystemNotices(rest));
  return shaped === rest && head === leading ? messages : [...head, ...shaped];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

/** Lays `fields` over `body`; a plain object over a plain object merges one level deep (into a new object: never the caller's). */
function mergeFields(body: Record<string, any>, fields: Record<string, unknown>): void {
  for (const [key, value] of Object.entries(fields)) {
    const existing = body[key];
    body[key] = isPlainObject(existing) && isPlainObject(value) ? { ...existing, ...value } : value;
  }
}

export class OpenAICompatibleProvider extends OpenAIProvider {
  override readonly providerName: ProviderType = "openai-compatible";

  private readonly promptCachingEnabled: boolean;
  private readonly promptCaching: Required<Omit<PromptCachingConfig, "enabled">>;
  private readonly replayReasoningContent: boolean;
  /** Send later system messages as they are (see `OpenAICompatibleProviderConfig.midConversationSystem`). */
  private readonly midConversationSystem: boolean;
  /** What answers `baseURL` (`serverType`, normalised): decides the reasoning wire form. */
  readonly serverType: ServerType;
  private readonly stripsReasoningSeparator: boolean;

  constructor(config: OpenAICompatibleProviderConfig) {
    super({
      provider: "openai",
      apiKey: config.apiKey,
      baseURL: config.baseURL,
      defaultModel: config.defaultModel,
      defaultHeaders: config.defaultHeaders,
      organization: config.organization,
      retry: config.retry,
      fetch: config.fetch,
      timeoutMs: config.timeoutMs,
      onModelRuleLearned: config.onModelRuleLearned,
      maxTokensParam: config.maxTokensParam,
      api: config.api,
      // Unlike OpenAI / Azure, "auto" on a compatible server means Chat
      // Completions (the 0.11 default): the model name is the operator's.
      // `responsesApiModels` still applies; `responsesApi: "auto"` opts in.
      _autoMeansChat: true,
      responsesApi: config.responsesApi,
      responsesApiModels: config.responsesApiModels,
      responsesStreaming: config.responsesStreaming,
      usageCounting: config.usageCounting,
    });
    this.promptCachingEnabled = config.prompt_caching?.enabled === true;
    this.promptCaching = {
      strategy: config.prompt_caching?.strategy ?? "auto",
      ttl: config.prompt_caching?.ttl ?? "5m",
    };
    this.replayReasoningContent = config.replayReasoningContent === true;
    this.midConversationSystem = config.midConversationSystem === true;
    this.serverType = normalizeServerType(config.serverType);
    this.stripsReasoningSeparator = leavesReasoningSeparator(this.serverType);
  }

  /**
   * Whether this request's answer can carry the blank line a reasoning template
   * leaves after split-off reasoning: a template server, on Chat Completions
   * (where the server's reasoning parser splits `</think>` out of the text). The
   * Responses API returns reasoning as items of its own and is left as sent.
   */
  private stripsSeparatorFor(request: ChatCompletionRequest): boolean {
    return this.stripsReasoningSeparator && !this.useResponsesApi(request);
  }

  /** The answer without the blank line a reasoning template leaves after split-off reasoning (see `stripsSeparatorFor`). */
  override async complete(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    const response = await super.complete(request);
    return this.stripsSeparatorFor(request) ? stripAnswerSeparator(response) : response;
  }

  override async *completeStream(request: ChatCompletionRequest): AsyncGenerator<ChatCompletionChunk, void, unknown> {
    const chunks = super.completeStream(request);
    if (this.stripsSeparatorFor(request)) yield* stripStreamSeparator(chunks);
    else yield* chunks;
  }

  /**
   * The request's reasoning in the form this server reads for this model
   * (`serverType` x the model's reasoning profile, see `models/serving.ts`):
   * `chat_template_kwargs`, a top-level `enable_thinking`, OpenRouter's
   * `reasoning`, or nothing. A combination without a plan keeps `reasoning_effort`.
   * `reasoning.providerExtras` still have the last word.
   */
  protected override applyChatReasoning(body: Record<string, any>, request: ChatCompletionRequest, modelId: string, rule: ResolvedModelRule): void {
    const plan = this.serverType === "generic"
      ? undefined
      : planServingReasoning({ serverType: this.serverType, model: modelId, reasoning: request.reasoning, rule });
    if (!plan) {
      super.applyChatReasoning(body, request, modelId, rule);
      return;
    }
    mergeFields(body, plan.fields);
    if (request.reasoning?.providerExtras) mergeFields(body, request.reasoning.providerExtras);
  }

  /**
   * Shapes the messages for the server before the body is built: a system message
   * after the conversation began becomes `<system-reminder>` user text at its place
   * and adjoining user messages are joined (unless `midConversationSystem`), then
   * this provider's cache markers go on (when `prompt_caching` is on).
   */
  protected override buildRequestBody(request: ChatCompletionRequest, stream: boolean, overlay?: RulePatch): Record<string, any> {
    let messages = this.midConversationSystem ? request.messages : shapeForStrictTemplates(request.messages);
    if (this.promptCachingEnabled) messages = applyCacheMarkers(messages, this.promptCaching);
    return super.buildRequestBody(messages === request.messages ? request : { ...request, messages }, stream, overlay);
  }

  /** The Responses API takes system input anywhere, but a compatible server may not: same shaping as Chat Completions. */
  protected override buildResponsesBody(request: ChatCompletionRequest, overlay?: RulePatch, opts?: { replayReasoning?: boolean }): Record<string, any> {
    const messages = this.midConversationSystem ? request.messages : shapeForStrictTemplates(request.messages);
    return super.buildResponsesBody(messages === request.messages ? request : { ...request, messages }, overlay, opts);
  }

  /**
   * Chat Completions message with what only a compatible server takes:
   * `cache_control` on text parts the caller (or `prompt_caching`) marked, and,
   * with `replayReasoningContent`, the assistant's reasoning text as
   * `reasoning_content`. OpenAI and Azure never get either field.
   */
  protected override toOpenAIMessage(m: UnifiedMessage): Record<string, any> {
    const msg = super.toOpenAIMessage(m);
    if (Array.isArray(m.content) && Array.isArray(msg.content)) {
      m.content.forEach((part, i) => {
        if (part.type === "text" && part.cacheControl && msg.content[i]?.type === "text") {
          msg.content[i] = { ...msg.content[i], cache_control: wireCacheControl(part.cacheControl) };
        }
      });
    }
    if (this.replayReasoningContent && m.role === "assistant") {
      const text = m.reasoning?.summary;
      if (typeof text === "string" && text.length > 0) msg.reasoning_content = text;
    }
    return msg;
  }
}
