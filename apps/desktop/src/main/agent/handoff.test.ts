import { describe, expect, it } from 'vitest';
import type { AgentItem } from '@shared/agent';
import {
  CONTEXT_HEADING,
  RULES_HEADING,
  composeHandoff,
  digestEntries,
  digestOf,
  handoffPrompt,
  parseHandoff,
  rulesIn,
  verbatimLines,
  writeHandoff,
} from './handoff';

const user = (text: string, id = text): AgentItem => ({ kind: 'user', id, text });
const agent = (text: string): AgentItem => ({
  kind: 'assistant',
  id: text,
  text,
  thinking: 'hidden',
  model: 'm',
});
const call = (name: string, subject: string): AgentItem => ({
  kind: 'tool',
  id: `${name}${subject}`,
  name,
  subject,
  input: {},
  status: 'done',
  output: 'secret output',
});

describe('digest', () => {
  it('reads prompts, replies and one line per call, never output or thinking', () => {
    const digest = digestOf(
      digestEntries([user('Train it'), call('Read', 'train.py'), agent('Done')]),
    );
    expect(digest).toBe('[User] Train it\n[Tool] Read train.py\n[Agent] Done');
    expect(digest).not.toContain('secret output');
    expect(digest).not.toContain('hidden');
  });

  it('drops tool lines first, then replies, then older prompts, keeping the first', () => {
    const entries = digestEntries([
      user('first task'),
      call('Read', 'a'.repeat(40)),
      agent('b'.repeat(40)),
      user('second'),
      user('third'),
    ]);
    expect(digestOf(entries, 90)).toBe('[User] first task\n[User] second\n[User] third');
    expect(digestOf(entries, 40)).toBe('[User] first task\n[User] third');
  });
});

describe('verbatimLines', () => {
  const source = 'Please never use em dashes in the docs.\nKeep the API types in shared/.';

  it('keeps quotes of the user and drops what they never wrote', () => {
    const raw =
      '- never use em dashes\n1. Keep the API types in shared/.\nAlways write tests\nNONE';
    expect(verbatimLines(raw, source)).toEqual([
      'never use em dashes',
      'Keep the API types in shared/.',
    ]);
  });

  it('accepts a trailing period the user never typed and folds case and spaces', () => {
    expect(verbatimLines('"Never   use em dashes in the docs."', source)).toEqual([
      'Never use em dashes in the docs.',
    ]);
    expect(verbatimLines('never use em dashes.', source)).toEqual(['never use em dashes']);
  });

  it('drops duplicates and caps the count', () => {
    const raw = 'never use em dashes\nnever use em dashes\nKeep the API types';
    expect(verbatimLines(raw, source, 1)).toEqual(['never use em dashes']);
  });
});

describe('parseHandoff and composeHandoff', () => {
  const reply =
    'RELATED: yes\nRULES:\nnever use em dashes\nCONTEXT:\nTraining works — next is eval.\n';

  it('parses the three parts', () => {
    expect(parseHandoff(reply)).toEqual({
      related: true,
      rules: 'never use em dashes',
      context: 'Training works — next is eval.',
    });
    expect(parseHandoff('Sure! Here it is')).toBeNull();
  });

  it('carries context only when related, and rules either way', () => {
    const source = 'never use em dashes';
    const related = composeHandoff(parseHandoff(reply)!, source)!;
    expect(related).toBe(
      `${CONTEXT_HEADING}\nTraining works, next is eval.\n\n${RULES_HEADING}\n- never use em dashes`,
    );
    const unrelated = composeHandoff({ ...parseHandoff(reply)!, related: false }, source);
    expect(unrelated).toBe(`${RULES_HEADING}\n- never use em dashes`);
    expect(composeHandoff({ related: false, rules: 'NONE', context: 'NONE' }, source)).toBeNull();
  });

  it('reads the rules a standing text carries, for the next handoff', () => {
    expect(rulesIn(`${CONTEXT_HEADING}\nx\n\n${RULES_HEADING}\n- one\n- two`)).toEqual([
      'one',
      'two',
    ]);
    expect(rulesIn(null)).toEqual([]);
  });
});

describe('writeHandoff', () => {
  it('asks once and lets rules carried from earlier through the verbatim filter', async () => {
    const prompts: string[] = [];
    const standing = `${RULES_HEADING}\n- keep runs under 10 minutes`;
    const result = await writeHandoff({
      items: [user('Add a learning rate schedule')],
      standingText: standing,
      nextPrompt: 'Now plot the loss',
      ask: async (prompt) => {
        prompts.push(prompt);
        return {
          text: 'RELATED: yes\nRULES:\nkeep runs under 10 minutes\nmade up rule\nCONTEXT:\nAdded a cosine schedule.',
          error: null,
        };
      },
    });
    expect(prompts).toHaveLength(1);
    expect(prompts[0]).toContain('The next message:\nNow plot the loss');
    expect(result.text).toContain('Added a cosine schedule.');
    expect(result.text).toContain('- keep runs under 10 minutes');
    expect(result.text).not.toContain('made up rule');
  });

  it('says why when the model fails or answers in another form', async () => {
    const failed = await writeHandoff({
      items: [user('x')],
      standingText: null,
      nextPrompt: null,
      ask: async () => ({ text: '', error: 'Signed out' }),
    });
    expect(failed).toEqual({ text: null, error: 'Signed out' });
    const garbled = await writeHandoff({
      items: [user('x')],
      standingText: null,
      nextPrompt: null,
      ask: async () => ({ text: 'no format', error: null }),
    });
    expect(garbled.error).toMatch(/could not be read/);
  });

  it('tells the model the work always carries when the user asked for the handoff', () => {
    expect(handoffPrompt(null, '', null)).toContain('RELATED: always yes.');
    expect(handoffPrompt(null, '', 'next')).not.toContain('always yes');
  });
});
