/**
 * Recalled memory reaches the model on every policy, `raw` included, as a
 * system notice written into the transcript right after the user message it was
 * recalled for. It is never rendered into the head of the request: a block there
 * that changes when a fact is learned rewrites the start of every later request
 * (the provider's prompt cache misses from it, and Claude's signed thinking after
 * it no longer verifies).
 */
import { describe, it, expect } from 'vitest';
import { normalizeSmartAgentOptions } from '../../src/index.js';
import { appendMemoryNotice, buildModelMessages } from '../../src/smart/contextPolicy.js';
import type { Message, SmartState } from '../../src/types.js';

function resolvedRaw() {
  return normalizeSmartAgentOptions({
    name: 'Raw',
    model: {} as never,
    context: { policy: 'raw' },
    limits: { maxContextTokens: 100_000 },
  } as never);
}

const FACT = { key: 'language', value: 'Answers in Turkish', sourceTurn: 1, confidence: 0.9 };
const OTHER = { key: 'city', value: 'Lives in Izmir', sourceTurn: 2, confidence: 0.9 };

describe('raw context policy and recalled memory', () => {
  it('sends the conversation as it is: memory comes from the notices in it, not from state', () => {
    const messages: Message[] = [
      { role: 'system', content: 'You are helpful.' },
      { role: 'user', content: 'Hi' },
      { role: 'assistant', content: 'Hello' },
      { role: 'user', content: 'What language do I want?' },
    ];
    const view = buildModelMessages({ messages, memoryFacts: [FACT] } as unknown as SmartState, resolvedRaw());

    expect(view).toEqual(messages);
  });

  it('writes the recalled facts as a notice right after the newest user message', () => {
    const messages: Message[] = [
      { role: 'system', content: 'You are helpful.' },
      { role: 'user', content: 'What language do I want?' },
    ];
    const next = appendMemoryNotice(messages as never, [FACT] as never) as Message[];

    expect(next).toHaveLength(3);
    expect(next.slice(0, 2)).toEqual(messages);
    expect(next[2]).toMatchObject({ role: 'system', name: 'memory_context' });
    expect(String(next[2].content)).toContain('Answers in Turkish');
    // The system prompt is untouched.
    expect(next[0]).toBe(messages[0]);
  });

  it('adds nothing when the facts are already in a notice of this conversation, and only the new ones otherwise', () => {
    const first = appendMemoryNotice([{ role: 'user', content: 'Hi' }] as never, [FACT] as never) as Message[];
    const secondTurn = [...first, { role: 'assistant', content: 'Merhaba' }, { role: 'user', content: 'Where do I live?' }] as Message[];

    expect(appendMemoryNotice(secondTurn as never, [FACT] as never)).toEqual(secondTurn);

    const withNew = appendMemoryNotice(secondTurn as never, [FACT, OTHER] as never) as Message[];
    expect(withNew).toHaveLength(secondTurn.length + 1);
    const notice = String(withNew[withNew.length - 1].content);
    expect(notice).toContain('Lives in Izmir');
    expect(notice).not.toContain('Answers in Turkish');
  });

  it('sends the conversation alone when nothing was recalled', () => {
    const messages: Message[] = [
      { role: 'system', content: 'You are helpful.' },
      { role: 'user', content: 'Hi' },
    ];
    expect(appendMemoryNotice(messages as never, [] as never)).toEqual(messages);
    const view = buildModelMessages({ messages, memoryFacts: [] } as unknown as SmartState, resolvedRaw());
    expect(view).toEqual(messages);
  });
});
