import type { Lesson } from './model';

/**
 * What the small model reads and learns: its vocabulary is the text's own tokens and the
 * tokens the full model thought most likely to come next. A decoder learns to predict
 * each next token of the text and, after the last, the full model's choice. An encoder
 * learns to fill in hidden tokens, as BERT was trained.
 */

export interface SmallText {
  /** Each small-model token: its text, and its id in the full model's tokenizer. */
  vocab: { text: string; id: number | null }[];
  /** The text in small-model ids. */
  ids: number[];
  lesson: Lesson;
  /** The small-model id that hides a token, for encoders. */
  mask: number | null;
}

/** How many of the full model's likeliest next tokens join the small vocabulary. */
export const CANDIDATES = 5;
/** Encoders learn from this many copies of the text, each with every fourth token hidden. */
const MASKED_COPIES = 4;

export function smallText(
  tokens: readonly { id: number; text: string }[],
  next: readonly { id: number; text: string }[] | null,
  causal: boolean,
): SmallText {
  const vocab: SmallText['vocab'] = [];
  const index = new Map<number, number>();
  const add = (id: number, text: string) => {
    let small = index.get(id);
    if (small === undefined) {
      small = vocab.length;
      index.set(id, small);
      vocab.push({ text, id });
    }
    return small;
  };
  const ids = tokens.map((token) => add(token.id, token.text));
  const candidates = (next ?? []).slice(0, CANDIDATES).map((entry) => add(entry.id, entry.text));
  if (causal) {
    const targets: (number | null)[] = ids.slice(1);
    targets.push(candidates[0] ?? null);
    return { vocab, ids, lesson: [{ ids, targets }], mask: null };
  }
  const mask = vocab.length;
  vocab.push({ text: '[MASK]', id: null });
  const copies = Math.min(ids.length, MASKED_COPIES);
  const lesson: Lesson = Array.from({ length: copies }, (_, copy) => ({
    ids: ids.map((id, i) => (i % copies === copy ? mask : id)),
    targets: ids.map((id, i) => (i % copies === copy ? id : null)),
  }));
  return { vocab, ids, lesson, mask };
}

/** A key that is the same whenever the same model would learn the same lesson. */
export function lessonKey(signature: string, text: SmallText): string {
  return JSON.stringify([signature, text.vocab.map((entry) => entry.id), text.lesson]);
}
