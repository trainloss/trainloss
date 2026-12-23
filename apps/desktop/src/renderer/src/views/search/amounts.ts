import { filesWithin, type HubSplit } from '@shared/hub';

/** How much of a split a download takes. */
export interface SplitChoice {
  name: string;
  taken: boolean;
  /** How many of its files, from the first. */
  files: number;
}

/** What is taken without asking for more: enough to train a small model on. */
const USUAL_BYTES = 2e9;
/** A split this small comes along with a large one, as validation data usually is. */
const SMALL_BYTES = 1e8;

const sum = (sizes: readonly number[]) => sizes.reduce((total, size) => total + size, 0);

/**
 * What the dialog starts with: all of a dataset of ordinary size. Of a large one it is the
 * first files of the training data, and the splits that hardly add to it.
 */
export function usualChoice(splits: readonly { name: string; files: number[] }[]): SplitChoice[] {
  const whole = sum(splits.flatMap(({ files }) => files)) <= USUAL_BYTES;
  const main = splits.find(({ name }) => name === 'train') ?? splits[0];
  return splits.map((split) => ({
    name: split.name,
    taken: whole || split === main || sum(split.files) <= SMALL_BYTES,
    files: whole ? split.files.length : filesWithin(split.files, USUAL_BYTES),
  }));
}

/** The size of what is taken of a split, and about how many rows that is. */
export function amountOf(
  choice: SplitChoice,
  sizes: readonly number[],
  split: HubSplit | undefined,
): { bytes: number; rows: number | null; exact: boolean } {
  const bytes = sum(sizes.slice(0, choice.files));
  const whole = sum(sizes);
  const exact = choice.files >= sizes.length;
  if (!split?.rows || !whole) return { bytes, rows: null, exact };
  return { bytes, rows: exact ? split.rows : Math.round((split.rows * bytes) / whole), exact };
}
