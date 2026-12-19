import { describe, expect, it } from 'vitest';
import type { AgentItem } from '@shared/agent';
import { applyUpdate, editLines, EMPTY_AGENT, isWaiting } from './items';

const user = (id: string, text = 'hi'): AgentItem => ({ kind: 'user', id, text });
const assistant = (id: string, text: string): AgentItem => ({
  kind: 'assistant',
  id,
  text,
  thinking: '',
  model: 'm',
});
const tool = (status: Extract<AgentItem, { kind: 'tool' }>['status']): AgentItem => ({
  kind: 'tool',
  id: 't',
  name: 'read_file',
  subject: 'a.py',
  input: {},
  status,
  output: '',
});

describe('applyUpdate', () => {
  const base = (items: AgentItem[], running: boolean) => ({ ...EMPTY_AGENT, items, running });

  it('appends new items and replaces existing ones in place', () => {
    const state = base([user('1'), assistant('2', 'Hel')], true);
    const next = applyUpdate(state, { items: [assistant('2', 'Hello'), user('3')] });
    expect(next.items.map((item) => item.id)).toEqual(['1', '2', '3']);
    expect(next.items[1]).toMatchObject({ text: 'Hello' });
    expect(next.running).toBe(true);
    expect(state.items[1]).toMatchObject({ text: 'Hel' });
  });

  it('replaces the whole state when another conversation is shown', () => {
    const state = base([user('1')], true);
    const shown = { ...EMPTY_AGENT, items: [user('9')] };
    expect(applyUpdate(state, { state: shown, running: true })).toEqual({
      ...shown,
      running: true,
    });
  });

  it('keeps what an update leaves out', () => {
    const state = { ...base([], false), status: 'Compacting…' };
    expect(applyUpdate(state, { running: true }).status).toBe('Compacting…');
    expect(applyUpdate(state, { status: null }).status).toBeNull();
  });
});

describe('isWaiting', () => {
  it('is true while nothing on screen shows progress', () => {
    expect(isWaiting([user('1')], true)).toBe(true);
    expect(isWaiting([user('1'), assistant('2', '')], true)).toBe(true);
    expect(isWaiting([user('1'), tool('done')], true)).toBe(true);
  });

  it('is false while text streams, a tool runs or approval is pending', () => {
    expect(isWaiting([user('1'), assistant('2', 'Hi')], true)).toBe(false);
    expect(isWaiting([tool('running')], true)).toBe(false);
    expect(isWaiting([tool('approval')], true)).toBe(false);
    expect(isWaiting([user('1')], false)).toBe(false);
  });
});

describe('editLines', () => {
  it('keeps shared lines and marks the changed ones', () => {
    expect(editLines('a\nb\nc', 'a\nB\nc')).toEqual([
      { kind: 'same', text: 'a' },
      { kind: 'removed', text: 'b' },
      { kind: 'added', text: 'B' },
      { kind: 'same', text: 'c' },
    ]);
  });

  it('handles pure insertions and deletions', () => {
    expect(editLines('a\nc', 'a\nb\nc').map((line) => line.kind)).toEqual([
      'same',
      'added',
      'same',
    ]);
    expect(editLines('a\nb', 'a').map((line) => line.kind)).toEqual(['same', 'removed']);
    expect(editLines('x', 'x\nx').map((line) => line.kind)).toEqual(['same', 'added']);
  });
});
