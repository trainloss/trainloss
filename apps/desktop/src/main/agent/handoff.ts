import type { AgentItem } from '@shared/agent';

/**
 * Handoffs: when a conversation gives way to a new one, a model reads the old one once
 * and writes what the new one starts from. Nothing runs while a conversation goes on.
 *
 * The model reads the user's messages, the agent's replies and one line per tool call
 * (never tool output), plus what the old conversation itself started from, and answers:
 * - RULES: the user's standing instructions, each kept only when it occurs word for word
 *   in the user's own messages or in the instructions carried so far, so nothing invented
 *   or paraphrased enters, and rules travel down a chain of conversations;
 * - CONTEXT: where the work stood, carried only when the next message goes on with it;
 * - RELATED: whether the next message goes on with the earlier work. A handoff the user
 *   asked for always carries the work.
 *
 * The result becomes the new conversation's standing text: it rides the system prompt,
 * never the user's message, and is the same on every turn so providers can cache it.
 */

/** Characters of the conversation the model reads. */
const DIGEST_CAP = 60_000;
const PROMPT_CAP = 6_000;
const REPLY_CAP = 1_500;
const TOOL_CAP = 160;
const RULES_CAP = 40;
const RULE_LENGTH = 400;
const CONTEXT_CAP = 4_000;

export const CONTEXT_HEADING =
  "Handoff from this project's previous conversation with the agent. Where the work stood when it ended:";

export const RULES_HEADING =
  'Standing instructions the user gave earlier in this project, in their own words. They still apply:';

export const CARRY_HEADING =
  'This conversation so far, from before it moved to this model. Oldest first:';

export function clip(text: string, cap: number): string {
  const trimmed = text.trim();
  return trimmed.length > cap ? `${trimmed.slice(0, cap)} [cut]` : trimmed;
}

interface DigestEntry {
  who: 'User' | 'Agent' | 'Tool';
  text: string;
}

/** The conversation as lines a model reads, from its items. */
export function digestEntries(items: AgentItem[]): DigestEntry[] {
  const entries: DigestEntry[] = [];
  for (const item of items) {
    if (item.kind === 'user' && item.text.trim()) {
      entries.push({ who: 'User', text: clip(item.text, PROMPT_CAP) });
    } else if (item.kind === 'assistant' && item.text.trim()) {
      entries.push({ who: 'Agent', text: clip(item.text, REPLY_CAP) });
    } else if (item.kind === 'tool') {
      entries.push({ who: 'Tool', text: clip(`${item.name} ${item.subject}`, TOOL_CAP) });
    }
  }
  return entries;
}

/**
 * Within the cap: tool lines go first when it is too long, then the agent's replies, then
 * the oldest messages (the first one, which set the task, stays).
 */
export function digestOf(entries: DigestEntry[], cap = DIGEST_CAP): string {
  const kept = [...entries];
  let size = kept.reduce((sum, entry) => sum + entry.text.length + 10, 0);
  for (const who of ['Tool', 'Agent', 'User'] as const) {
    for (let index = who === 'User' ? 1 : 0; index < kept.length && size > cap;) {
      if (kept[index]!.who === who) {
        size -= kept[index]!.text.length + 10;
        kept.splice(index, 1);
      } else index += 1;
    }
  }
  return kept.map((entry) => `[${entry.who}] ${entry.text}`).join('\n');
}

function key(text: string): string {
  return text.replace(/\s+/g, ' ').trim().toLowerCase();
}

/**
 * The lines the model returned, kept only when they really are the user's words: each
 * must occur in `source`, whitespace and case folded. Dashes fold to hyphens; NONE is
 * nothing.
 */
export function verbatimLines(raw: string, source: string, max = RULES_CAP): string[] {
  const haystack = key(source);
  const out: string[] = [];
  const seen = new Set<string>();
  for (const line of raw.replace(/```[a-z]*\n?|```/gi, '').split('\n')) {
    const text = line
      .replace(/^\s*(?:[-*•]|\d+[.)])\s+/, '')
      .replace(/^["'“‘]+|["'”’]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    if (!text || /^none\.?$/i.test(text) || text.length > RULE_LENGTH) continue;
    // A model often ends a quote with a period the user never typed there.
    const bare = text.replace(/[.;,!]+$/, '').trim();
    const quoted = haystack.includes(key(text)) ? text : bare;
    const folded = key(quoted);
    if (folded.length < 4 || seen.has(folded) || !haystack.includes(folded)) continue;
    seen.add(folded);
    out.push(quoted.replace(/[‒-―]/g, '-'));
    if (out.length >= max) break;
  }
  return out;
}

export function rulesBlock(lines: string[]): string | null {
  if (!lines.length) return null;
  return `${RULES_HEADING}\n${lines.map((line) => `- ${line}`).join('\n')}`;
}

/** The rules a standing text carries, so the next handoff can pass them on. */
export function rulesIn(standingText: string | null): string[] {
  if (!standingText) return [];
  const at = standingText.indexOf(RULES_HEADING);
  if (at === -1) return [];
  const lines: string[] = [];
  for (const line of standingText.slice(at + RULES_HEADING.length).split('\n')) {
    if (line.startsWith('- ')) lines.push(line.slice(2));
    else if (line.trim() !== '' || lines.length > 0) break;
  }
  return lines;
}

/** What the handoff model is asked. `nextPrompt` is null when the user asked for it. */
export function handoffPrompt(
  standingText: string | null,
  digest: string,
  nextPrompt: string | null,
): string {
  return [
    'You are writing a handoff. A user has been working with an AI agent in one conversation inside TrainLoss, a workbench for machine learning projects, and the work now moves to a new conversation that starts with no memory of the old one. Everything you need is below. Do not read or search any files.',
    '',
    'Reply in exactly this format and nothing else:',
    'RELATED: yes or no',
    'RULES:',
    'one instruction per line',
    'CONTEXT:',
    'the handoff text',
    '',
    nextPrompt === null
      ? 'RELATED: always yes.'
      : 'RELATED: yes when the next message goes on with or builds on the earlier work, no when it starts something unrelated.',
    "RULES: every standing instruction the user gave that should still apply to later work in this project, such as style rules, things never to touch or use, tools or libraries to prefer, naming or formatting rules, and lasting project requirements. Copy each one VERBATIM as a contiguous quote from the user's messages or from the earlier standing instructions, without numbering, bullets or quotation marks. Leave out one-off task requests. Write NONE when there are none.",
    'CONTEXT: when RELATED is yes, what the new conversation needs to carry on: the goal, what was done and where (files, commands, training runs, models), decisions and why, and what is left or was in progress. Plain sentences or short hyphen bullets, at most 300 words. Write NONE when RELATED is no.',
    '',
    'Never use em dashes or en dashes.',
    '',
    'What the earlier conversation started from:',
    standingText?.trim() || '(nothing)',
    '',
    'The earlier conversation:',
    digest || '(no messages)',
    ...(nextPrompt === null ? [] : ['', 'The next message:', clip(nextPrompt, PROMPT_CAP)]),
  ].join('\n');
}

/** The reply's three parts, from its first complete answer; null when it is not in the format. */
export function parseHandoff(
  reply: string,
): { related: boolean; rules: string; context: string } | null {
  const text = reply.replace(/\r\n/g, '\n');
  const related = /^[ \t]*RELATED:[ \t]*(yes|no)\b/im.exec(text);
  const rules = /^[ \t]*RULES:[ \t]*/im.exec(text);
  if (!rules) return null;
  const afterRules = rules.index + rules[0].length;
  const context = /^[ \t]*CONTEXT:[ \t]*/im.exec(text.slice(afterRules));
  if (!context) return null;
  const contextStart = afterRules + context.index + context[0].length;
  const next = /^[ \t]*(?:RELATED|RULES):/im.exec(text.slice(contextStart));
  return {
    related: related ? related[1]!.toLowerCase() === 'yes' : true,
    rules: text.slice(afterRules, afterRules + context.index).trim(),
    context: text.slice(contextStart, next ? contextStart + next.index : undefined).trim(),
  };
}

/** Em and en dashes out of model text: a spaced one reads as a comma. */
function noDashes(text: string): string {
  return text.replace(/\s+[‒-―]\s+/g, ', ').replace(/[‒-―]/g, '-');
}

/** The handoff text from a parsed reply and the words its rules must quote. */
export function composeHandoff(
  parsed: { related: boolean; rules: string; context: string },
  source: string,
): string | null {
  const parts: string[] = [];
  const context = noDashes(parsed.context);
  if (parsed.related && context && !/^none\.?$/i.test(context)) {
    parts.push(`${CONTEXT_HEADING}\n${clip(context, CONTEXT_CAP)}`);
  }
  const rules = rulesBlock(verbatimLines(parsed.rules, source));
  if (rules) parts.push(rules);
  return parts.length ? parts.join('\n\n') : null;
}

export interface HandoffInput {
  items: AgentItem[];
  standingText: string | null;
  nextPrompt: string | null;
  /** Runs the model once, with no tools. */
  ask(prompt: string): Promise<{ text: string; error: string | null }>;
}

export async function writeHandoff(
  input: HandoffInput,
): Promise<{ text: string | null; error: string | null }> {
  const prompts = input.items.filter((item) => item.kind === 'user').map((item) => item.text);
  const source = [...prompts, ...rulesIn(input.standingText)].join('\n');
  const reply = await input.ask(
    handoffPrompt(input.standingText, digestOf(digestEntries(input.items)), input.nextPrompt),
  );
  if (reply.error) return { text: null, error: reply.error };
  const parsed = parseHandoff(reply.text);
  if (!parsed)
    return { text: null, error: 'The handoff came back in a form that could not be read' };
  return { text: composeHandoff(parsed, source), error: null };
}

/**
 * The conversation so far, for a model that takes over in the middle of it (the user
 * switched connections): newest turns kept first when it is long.
 */
export function carriedText(items: AgentItem[]): string | null {
  const entries = digestEntries(items);
  if (!entries.length) return null;
  return `${CARRY_HEADING}\n${digestOf(entries)}`;
}
