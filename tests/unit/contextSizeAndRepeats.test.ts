/**
 * Three ways a long run went wrong without saying so: the context grew past the
 * summarization threshold because only a text estimate was looked at, an answer
 * cut off by the output limit passed for a finished one, and a model repeated
 * one tool call until the whole budget was gone.
 */

import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createAgent, createSmartAgent, createTool, fromNativeProvider } from '../../src/index.js';
import { contextTokensForThreshold, measuredContextTokens } from '../../src/utils/contextSize.js';
import { countRepeatedToolRounds } from '../../src/utils/repeatedToolCalls.js';

type Turn = { content?: string; args?: Record<string, unknown>; prompt?: number; finish?: string };

function scriptedModel(next: (turn: number) => Turn) {
  const requests: any[][] = [];
  const model: any = {
    modelName: 'fake',
    bindTools() { return this; },
    async invoke(messages: any[]) {
      // The summarizer's own call: it asks for JSON and offers no turn of ours.
      const last = messages[messages.length - 1];
      if (/JSON object/.test(String(last?.content))) {
        model.summaries += 1;
        return { role: 'assistant', content: '{"narrative":"looked things up","open_questions":[],"decisions":[],"stable_facts":[],"user_directives":[]}' };
      }
      requests.push(messages);
      const turn = requests.length;
      const t = next(turn);
      return {
        role: 'assistant',
        content: t.content ?? '',
        ...(t.args ? { tool_calls: [{ id: `c${turn}`, type: 'function', function: { name: 'look', arguments: JSON.stringify(t.args) } }] } : {}),
        usage: { prompt_tokens: t.prompt ?? 100, completion_tokens: 10, total_tokens: (t.prompt ?? 100) + 10 },
        response_metadata: { finish_reason: t.finish ?? (t.args ? 'tool_calls' : 'stop') },
      };
    },
    summaries: 0,
  };
  return { model, requests };
}

const look = (func: (args: any) => unknown = () => 'nothing new') =>
  createTool({ name: 'look', description: 'looks', schema: z.object({ q: z.number() }), func: async (args: any) => func(args) as any });
const go = { messages: [{ role: 'user', content: 'go' }] } as any;
const call = (id: string, args: string) => ({ role: 'assistant', content: '', tool_calls: [{ id, function: { name: 'look', arguments: args } }] });
const result = (id: string, content: string) => ({ role: 'tool', tool_call_id: id, content });

describe('context size', () => {
  const answered = (prompt: number, extra = {}) => ({ role: 'assistant', content: 'a', usage: { prompt_tokens: prompt, completion_tokens: 50, ...extra } });

  it('is the last measured call plus what came after it', () => {
    const messages = [{ role: 'user', content: 'x' }, answered(9000), { role: 'user', content: 'y'.repeat(400) }];
    const size = measuredContextTokens(messages)!;
    expect(size).toBeGreaterThan(9050 + 90);
    expect(size).toBeLessThan(9050 + 130);
  });

  it('leaves out reasoning tokens and only ever raises the estimate', () => {
    expect(measuredContextTokens([answered(1000, { completion_tokens_details: { reasoning_tokens: 40 } })])).toBe(1010);
    const long = [{ role: 'user', content: 'x'.repeat(8000) }, answered(5)];
    expect(contextTokensForThreshold(long, long, 5000)).toBeGreaterThan(1900);
  });

  it('forgets a count taken before a compaction', () => {
    expect(measuredContextTokens([answered(9000), { role: 'user', name: 'context_summary', content: 's' }])).toBeUndefined();
    expect(measuredContextTokens([answered(9000), { role: 'tool', name: 'summarize_context', content: 's' }])).toBeUndefined();
  });

  it('waits for new material when a compaction could not get the measured size down', () => {
    const base = [{ role: 'user', name: 'context_summary', content: 's' }, answered(9000)];
    expect(contextTokensForThreshold(base, base, 5000)).toBeLessThan(5000);
    const grown = [...base, { role: 'tool', content: 'x'.repeat(8000) }];
    expect(contextTokensForThreshold(grown, grown, 5000)).toBeGreaterThan(9000);
  });

  it('reads the provider count on the streaming path too', async () => {
    let turn = 0;
    const usage = { inputTokens: 50_000, outputTokens: 5, totalTokens: 50_005, cachedInputTokens: 49_000, cachedWriteTokens: 0, cachedOutputTokens: 0, reasoningTokens: 0 };
    const provider: any = {
      providerName: 'openai-compatible', defaultModel: 'fake',
      async complete() { return { id: 's', model: 'fake', content: '{"stable_facts":[]}', toolCalls: [], usage: { ...usage, inputTokens: 10, totalTokens: 15 }, finishReason: 'stop' }; },
      async *completeStream() {
        turn += 1;
        if (turn <= 4) yield { id: 'x', model: 'fake', delta: { toolCalls: [{ id: `c${turn}`, name: 'look', arguments: `{"q":${turn}}` }] } };
        else yield { id: 'x', model: 'fake', delta: { content: 'done' } };
        yield { id: 'x', model: 'fake', delta: {}, usage, finishReason: turn <= 4 ? 'tool_calls' : 'stop' };
      },
    };
    const phases: string[] = [];
    const agent = createSmartAgent({ model: fromNativeProvider(provider), tools: [look()], summarization: { summaryTriggerTokens: 42_000 } } as any);
    const res = await agent.invoke(go, { stream: true, onEvent: (e: any) => { if (e.type === 'summarization') phases.push(e.phase ?? 'done'); } });
    expect(res.content).toBe('done');
    expect(phases).toContain('start');
  });

  it('tries a failing summary once per tool result, not again before the next model call', async () => {
    const { model } = scriptedModel((turn) => (turn <= 3 ? { args: { q: turn }, prompt: 50_000 } : { content: 'done' }));
    const starts: any[] = [];
    const invoke = model.invoke;
    model.invoke = async (messages: any[]) => {
      if (/JSON object/.test(String(messages.at(-1)?.content))) return { role: 'assistant', content: '{}' };
      return invoke(messages);
    };
    const agent = createSmartAgent({ model, tools: [look()], summarization: { summaryTriggerTokens: 42_000 } } as any);
    await agent.invoke(go, { onEvent: (e: any) => { if (e.type === 'summarization' && e.phase === 'start') starts.push(e); } });
    // Three tool results, the first one protected: the model has not read past it yet.
    expect(starts).toHaveLength(2);
  });

  it('summarizes when the provider counts more than the threshold although the estimate is small', async () => {
    const run = async (prompt: number) => {
      const { model, requests } = scriptedModel((turn) => (turn <= 6 ? { args: { q: turn }, prompt } : { content: 'done', prompt }));
      const agent = createSmartAgent({
        model, tools: [look(({ q }) => `row ${q} `.repeat(200))],
        summarization: { summaryTriggerTokens: 42_000 }, limits: { maxToolCalls: 20 },
      } as any);
      const res = await agent.invoke(go);
      expect(res.content).toBe('done');
      expect(requests.length).toBe(7);
      return model.summaries;
    };
    expect(await run(1000)).toBe(0);
    const summaries = await run(50_000);
    expect(summaries).toBeGreaterThanOrEqual(1);
    // The fake server keeps saying 50,000: no summary after every single call.
    expect(summaries).toBeLessThanOrEqual(2);
  });
});

describe('an answer cut off by the output limit', () => {
  for (const [name, create] of [['base', createAgent], ['smart', createSmartAgent]] as const) {
    it(`is returned and reported (${name} agent), and still passes the final answer gate`, async () => {
      const { model } = scriptedModel(() => ({ content: 'half an ans', finish: 'length' }));
      const events: any[] = [];
      const seen: string[] = [];
      const agent = (create as any)({
        model, tools: [look()],
        plugins: [{ name: 'gate', hooks: { preFinalAnswer: (input: any) => { seen.push(input.content); } } }],
      });
      const res = await agent.invoke(go, { onEvent: (e: any) => events.push(e) });
      expect(res.content).toBe('half an ans');
      expect(res.metadata.limitBreached).toMatch(/^maxOutputTokens/);
      expect(events.filter((e) => e.limitBreached)).toHaveLength(1);
      expect(seen).toEqual(['half an ans']);
    });
  }

  it('is not carried into the next invoke, and a normal answer reports nothing', async () => {
    const { model } = scriptedModel((turn) => (turn === 1 ? { content: 'half', finish: 'length' } : { content: 'whole' }));
    const agent = createAgent({ model, tools: [] });
    const first = await agent.invoke(go);
    const second = await agent.invoke({ ...first.state, messages: [...first.messages, { role: 'user', content: 'continue' }] } as any);
    expect(second.content).toBe('whole');
    expect(second.metadata.limitBreached).toBeUndefined();
    expect((second.state as any).ctx?.__answerCutOff).toBeUndefined();
  });
});

describe('repeated tool calls', () => {
  it('counts only identical rounds in a row', () => {
    const same = [call('a', '{"q":1}'), result('a', 'x'), call('b', '{"q":1}'), result('b', 'x')];
    expect(countRepeatedToolRounds(same)).toEqual({ count: 2, toolNames: ['look'] });
    expect(countRepeatedToolRounds([...same, call('c', '{"q":2}'), result('c', 'x')]).count).toBe(1);
    expect(countRepeatedToolRounds([...same, call('c', '{"q":1}'), result('c', 'y')]).count).toBe(1);
    expect(countRepeatedToolRounds([...same, { role: 'user', content: 'again' }, call('c', '{"q":1}'), result('c', 'x')]).count).toBe(1);
  });

  it('sees through a result in which only a measured time changed, and keeps real progress apart', () => {
    const rounds = (texts: string[]) => countRepeatedToolRounds(texts.flatMap((t, i) => [call(`c${i}`, '{}'), result(`c${i}`, t)])).count;
    // From a real run: the model timed the same code 15 times.
    expect(rounds([
      'test_fast: 12.380849123001099 []\nworst case: 0.005330324172973633 19999',
      'test_fast: 11.995267152786255 []\nworst case: 0.005387067794799805 19999',
      'test_fast: 11.908017873764038 []\nworst case: 0.005276918411254883 19999',
    ])).toBe(3);
    expect(rounds(['Ran 3 tests in 0.012s', 'Ran 3 tests in 0.009s'])).toBe(2);
    expect(rounds(['done in 12 ms at 2026-12-24T06:28:32.614Z', 'done in 9 ms at 2026-12-24T06:29:01.002Z'])).toBe(2);
    expect(rounds(['Ran 3 tests in 0.012s', 'Ran 4 tests in 0.009s'])).toBe(1);
    expect(rounds(['eta 40 s', 'eta 30 s'])).toBe(1);
    expect(rounds(['rate 1.0842', 'rate 1.0845'])).toBe(1);
  });

  it('compares what the tool returned, not the text the model was shown', () => {
    const shown = [call('a', '{}'), result('a', 'x #1'), call('b', '{}'), result('b', 'x #2')];
    const history = [{ tool_call_id: 'a', rawOutput: { v: 1 } }, { tool_call_id: 'b', rawOutput: { v: 1 } }];
    expect(countRepeatedToolRounds(shown).count).toBe(1);
    expect(countRepeatedToolRounds(shown, history).count).toBe(2);
  });

  for (const [name, create] of [['base', createAgent], ['smart', createSmartAgent]] as const) {
    it(`tells the model at the third round and stops at the tenth (${name} agent)`, async () => {
      let runs = 0;
      const { model, requests } = scriptedModel(() => ({ args: { q: 1 } }));
      const agent = (create as any)({ model, tools: [look(() => { runs += 1; return 'same'; })], limits: { maxToolCalls: 50 } });
      const res = await agent.invoke(go);
      const told = (messages: any[]) => messages.some((m) => m.name === 'repeated_tool_call');
      expect(told(requests[2])).toBe(false);
      expect(told(requests[3])).toBe(true);
      expect(runs).toBe(10);
      expect(res.metadata.limitBreached).toMatch(/^maxRepeatedToolCalls \(look called 10 times/);
    });
  }

  it('lets the model recover after the notice', async () => {
    const { model } = scriptedModel((turn) => (turn <= 3 ? { args: { q: 1 } } : { content: 'done' }));
    const res = await createAgent({ model, tools: [look()] }).invoke(go);
    expect(res.content).toBe('done');
    expect(res.metadata.limitBreached).toBeUndefined();
  });

  it('leaves polling with changing results alone, and 0 turns both off', async () => {
    const run = async (func: () => unknown, limits: any) => {
      const { model, requests } = scriptedModel((turn) => (turn <= 14 ? { args: { q: 1 } } : { content: 'done' }));
      const res = await createAgent({ model, tools: [look(func)], limits: { maxToolCalls: 30, ...limits } }).invoke(go);
      expect(res.content).toBe('done');
      expect(requests.at(-1)!.some((m) => m.name === 'repeated_tool_call')).toBe(false);
    };
    let n = 0;
    await run(() => `progress ${n++}`, {});
    await run(() => 'same', { repeatedToolCallNotice: 0, maxRepeatedToolCalls: 0 });
  });
});
