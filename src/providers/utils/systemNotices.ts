/**
 * System messages that do not lead the conversation.
 *
 * The agent loop writes context into the conversation where it arises — a
 * memory notice after the user message it was recalled for, plugin context,
 * a reflection after a tool round — and never into the system prompt, so the
 * head of every request (what a provider caches, what Claude's signed thinking
 * is bound to) stays the same for the whole conversation.
 *
 * Providers differ in what they accept there:
 *  - OpenAI and Azure take a `system` message anywhere.
 *  - Claude takes a mid-conversation `role: "system"` message on the models
 *    that support it, and only right after a user turn.
 *  - Bedrock Converse and Gemini have no such message; strict open-weight chat
 *    templates (Qwen3.5+, Gemma, Mistral) refuse one ("System message must be at
 *    the beginning").
 *
 * Where it is not accepted, the notice is written into the user side of the
 * conversation, wrapped in a `<system-reminder>` tag, at the same place. It is
 * NEVER moved into the provider's top-level system field: that would rewrite
 * the head of every later request.
 *
 * Every function here is a pure function of its input, so the same history
 * always renders to the same request.
 */

import type { ContentPart, UnifiedMessage } from "../types.js";

export const SYSTEM_NOTICE_TAG = "system-reminder";

/** The text of a message: a string, or its text parts joined by newlines. */
export function messageText(message: Pick<UnifiedMessage, "content">): string {
  const content = message.content as unknown;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part: any) => part && part.type === "text" && typeof part.text === "string")
    .map((part: any) => part.text as string)
    .join("\n");
}

export function wrapSystemNotice(text: string): string {
  return `<${SYSTEM_NOTICE_TAG}>\n${text}\n</${SYSTEM_NOTICE_TAG}>`;
}

/** The leading system messages (the system prompt) and everything after them. */
export function splitLeadingSystem(messages: UnifiedMessage[]): { leading: UnifiedMessage[]; rest: UnifiedMessage[] } {
  let index = 0;
  while (index < messages.length && messages[index].role === "system") index += 1;
  return { leading: messages.slice(0, index), rest: messages.slice(index) };
}

/**
 * The leading system messages as ONE message, for chat templates that take a
 * system message only as the very first message (Qwen3.5: "System message must
 * be at the beginning" for a second one, even right after the first). Texts are
 * joined in order with a blank line; the first message's fields are kept, its
 * `name` dropped. One message or none is returned as it is.
 */
export function mergeLeadingSystemMessages(leading: UnifiedMessage[]): UnifiedMessage[] {
  if (leading.length <= 1) return leading;
  const { name: _dropped, ...first } = leading[0];
  const allText = leading.every((message) => typeof message.content === "string");
  const content = allText
    ? leading.map((message) => message.content as string).filter(Boolean).join("\n\n")
    : leading.flatMap((message, index) => {
      const parts = asParts(message.content);
      return index === 0 || parts.length === 0 ? parts : [{ type: "text", text: "\n\n" } as ContentPart, ...parts];
    });
  return [{ ...first, content } as UnifiedMessage];
}

function isPlainUser(message: UnifiedMessage | undefined): boolean {
  return message?.role === "user" && !message.toolCallId;
}

/** The user messages `inlineSystemNotices` made out of a notice alone. */
const noticeMessages = new WeakSet<UnifiedMessage>();

function asParts(content: UnifiedMessage["content"]): ContentPart[] {
  if (typeof content === "string") return content ? [{ type: "text", text: content }] : [];
  return Array.isArray(content) ? content : [];
}

function appendText(message: UnifiedMessage, text: string): UnifiedMessage {
  if (typeof message.content === "string") {
    return { ...message, content: message.content ? `${message.content}\n\n${text}` : text };
  }
  return { ...message, content: [...asParts(message.content), { type: "text", text }] };
}

/**
 * Rewrites every system message in `messages` as user-side text at the same
 * place: appended to the user message right before it, or as a user message
 * of its own after anything else (an assistant turn, a tool result). Call it on
 * the messages AFTER the leading system prompt. Empty notices are dropped.
 */
export function inlineSystemNotices(messages: UnifiedMessage[]): UnifiedMessage[] {
  if (!messages.some((message) => message.role === "system")) return messages;
  const out: UnifiedMessage[] = [];
  for (const message of messages) {
    if (message.role !== "system") {
      out.push(message);
      continue;
    }
    const text = messageText(message);
    if (!text.trim()) continue;
    const notice = wrapSystemNotice(text);
    const previous = out[out.length - 1];
    if (isPlainUser(previous)) {
      const joined = appendText(previous, notice);
      if (noticeMessages.has(previous)) noticeMessages.add(joined);
      out[out.length - 1] = joined;
    } else {
      const own: UnifiedMessage = { role: "user", content: notice };
      noticeMessages.add(own);
      out.push(own);
    }
  }
  return out;
}

/**
 * Joins a user message that `inlineSystemNotices` made out of a notice alone
 * with the plain user message next to it, for wires and chat templates that
 * require the roles to alternate. Two user messages the caller sent in a row are
 * left as they are. The first message's fields are kept, its `name` dropped (the
 * joined message is no longer it).
 */
export function mergeConsecutiveUserMessages(messages: UnifiedMessage[]): UnifiedMessage[] {
  let merged = false;
  const out: UnifiedMessage[] = [];
  for (const message of messages) {
    const previous = out[out.length - 1];
    if (isPlainUser(message) && isPlainUser(previous) && (noticeMessages.has(previous) || noticeMessages.has(message))) {
      const { name: _dropped, ...rest } = previous;
      out[out.length - 1] = typeof previous.content === "string" && typeof message.content === "string"
        ? { ...rest, content: [previous.content, message.content].filter(Boolean).join("\n\n") }
        : { ...rest, content: [...asParts(previous.content), ...asParts(message.content)] };
      merged = true;
      continue;
    }
    out.push(message);
  }
  return merged ? out : messages;
}
