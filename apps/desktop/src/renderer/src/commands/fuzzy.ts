export interface FuzzyMatch {
  score: number;
  /** Indices of matched characters in the candidate. */
  positions: number[];
}

/**
 * Matches `query` as a subsequence of `candidate`, case-insensitively. Consecutive
 * matches and matches at word starts score higher. Returns null when there is no match.
 */
export function fuzzyMatch(query: string, candidate: string): FuzzyMatch | null {
  const q = query.trim().toLowerCase();
  if (q.length === 0) return { score: 0, positions: [] };
  const c = candidate.toLowerCase();

  const positions: number[] = [];
  let score = 0;
  let from = 0;
  let previous = -2;

  for (const char of q) {
    if (char === ' ') continue;
    const index = c.indexOf(char, from);
    if (index === -1) return null;
    const atWordStart = index === 0 || /[\s:/._-]/.test(c[index - 1] ?? '');
    score += 1;
    if (index === previous + 1) score += 3;
    if (atWordStart) score += 2;
    positions.push(index);
    previous = index;
    from = index + 1;
  }

  score -= candidate.length * 0.01;
  return { score, positions };
}
