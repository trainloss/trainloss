/** Numbers and dates the way the Search page writes them. */

const compactNumber = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
});

/** A count for a tight place: 1.2M. */
export const compact = (value: number) => compactNumber.format(value);

const day = new Intl.DateTimeFormat('en-US', { dateStyle: 'medium' });

/** A date of the Hub as a day: Feb 6, 2025. Null when there is none. */
export function dayOf(date: string | null): string | null {
  const time = Date.parse(date ?? '');
  return Number.isNaN(time) ? null : day.format(time);
}

const relative = new Intl.RelativeTimeFormat('en-US', { numeric: 'auto' });
const UNITS: readonly [unit: Intl.RelativeTimeFormatUnit, seconds: number][] = [
  ['year', 31_557_600],
  ['month', 2_629_800],
  ['week', 604_800],
  ['day', 86_400],
  ['hour', 3600],
  ['minute', 60],
];

/** How long ago something was, in words: 3 months ago. Null when it is not known. */
export function ago(date: string | null, now = Date.now()): string | null {
  const time = Date.parse(date ?? '');
  if (Number.isNaN(time)) return null;
  const seconds = Math.max(0, (now - time) / 1000);
  for (const [unit, length] of UNITS) {
    if (seconds >= length) return relative.format(-Math.floor(seconds / length), unit);
  }
  return 'just now';
}

/** A list of authors, shortened after the first few. */
export function authorList(authors: readonly string[], most = 3): string {
  if (authors.length <= most) return authors.join(', ');
  return `${authors.slice(0, most).join(', ')} and ${authors.length - most} more`;
}

/** What results are narrowed to, from the Hub's tag for it. */
export function relatedLabel(related: string): string {
  const [kind = '', ...rest] = related.split(':');
  const id = rest.join(':');
  const name = id.split('/').pop() ?? id;
  if (kind === 'arxiv') return `Cites arXiv ${id}`;
  if (kind === 'base_model') return `Made from ${name}`;
  return `Trained on ${name}`;
}
