/**
 * Unit Tests for utils/toolPairing.ts
 */

import { describe, it, expect } from 'vitest';
import { MISSING_TOOL_RESULT, pairToolResults } from '../../../src/utils/toolPairing.js';

const call = (id: string, name = `tool_${id}`) => ({ id, type: 'function', function: { name, arguments: '{}' } });
const asks = (...ids: string[]) => ({ role: 'assistant', content: '', tool_calls: ids.map((id) => call(id)) });
const result = (id: string, content = `result ${id}`) => ({ role: 'tool', tool_call_id: id, name: `tool_${id}`, content });
const user = (content: string) => ({ role: 'user', content });

/** `user`, `assistant`, or the call id and text of a tool result. */
const shape = (messages: any[]) =>
  messages.map((m) => (m.role === 'tool' ? `${m.tool_call_id}: ${m.content}` : m.role));

describe('pairToolResults', () => {
  it('leaves a transcript that is already paired as it is', () => {
    const messages = [user('q'), asks('a', 'b'), result('a'), result('b'), { role: 'assistant', content: 'done' }];
    expect(pairToolResults(messages)).toEqual(messages);
  });

  it('puts results that came in another order in the order of the calls, without placeholders', () => {
    const messages = [user('q'), asks('a', 'b', 'c'), result('b'), result('c'), result('a')];
    expect(shape(pairToolResults(messages))).toEqual(['user', 'assistant', 'a: result a', 'b: result b', 'c: result c']);
  });

  it('gives a placeholder to the calls without a result, and only to those', () => {
    const paired = pairToolResults([asks('a', 'b', 'c'), result('c'), user('next')]);
    expect(shape(paired)).toEqual([
      'assistant',
      `a: ${MISSING_TOOL_RESULT}`,
      `b: ${MISSING_TOOL_RESULT}`,
      'c: result c',
      'user',
    ]);
    expect(paired[1].name).toBe('tool_a');
  });

  it('moves a result that came after another message back to its call', () => {
    const messages = [asks('a', 'b'), result('a'), user('meanwhile'), result('b')];
    expect(shape(pairToolResults(messages))).toEqual(['assistant', 'a: result a', 'b: result b', 'user']);
  });

  it('keeps one result per call and drops a result whose call is not in the request', () => {
    const messages = [result('gone'), asks('a'), result('a', 'first'), result('a', 'second'), result('other')];
    expect(shape(pairToolResults(messages))).toEqual(['assistant', 'a: first']);
  });

  it('pairs each turn with its own results when a provider reuses call ids', () => {
    const messages = [asks('call_0'), result('call_0', 'one'), asks('call_0'), result('call_0', 'two'), asks('call_0')];
    expect(shape(pairToolResults(messages))).toEqual([
      'assistant',
      'call_0: one',
      'assistant',
      'call_0: two',
      'assistant',
      `call_0: ${MISSING_TOOL_RESULT}`,
    ]);
  });

  it('reads the calls of a message that has them in additional_kwargs only', () => {
    const messages = [{ role: 'assistant', content: '', additional_kwargs: { tool_calls: [call('a'), call('b')] } }, result('b'), result('a')];
    expect(shape(pairToolResults(messages))).toEqual(['assistant', 'a: result a', 'b: result b']);
  });

  it('does not change its input', () => {
    const messages = [asks('a', 'b'), result('b'), result('a')];
    const before = JSON.parse(JSON.stringify(messages));
    pairToolResults(messages);
    expect(messages).toEqual(before);
  });
});
