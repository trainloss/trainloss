import { PAPERS } from '@trainloss/models';
import { arxivId, isArxivId } from './hub';

/**
 * A paper TrainLoss can open: a built-in one, one of a model entry's own papers, or any
 * paper on arXiv.
 */
export type PaperRef =
  | { kind: 'builtin'; id: string }
  | { kind: 'custom'; model: string; id: string }
  | { kind: 'arxiv'; id: string };

const SLUG = /^[a-z0-9][a-z0-9-]{0,63}$/;

/** Built-in papers by their arXiv number, so each paper has one name and one copy. */
const BUILT_IN = new Map(
  [...PAPERS.values()].flatMap((paper): [string, string][] => {
    const number = arxivId(paper.identifier ?? '');
    return number ? [[number, paper.id]] : [];
  }),
);

/** The paper with an arXiv number, which is a built-in one when TrainLoss has it. */
export function arxivPaper(number: string): PaperRef {
  const builtIn = BUILT_IN.get(number);
  return builtIn ? { kind: 'builtin', id: builtIn } : { kind: 'arxiv', id: number };
}

/**
 * The name a paper goes by in tools and tabs: its id for a built-in paper,
 * `custom:<model>/<paper>` for a model entry's paper, and `arxiv:<number>` for another
 * paper on arXiv.
 */
export function paperKey(ref: PaperRef): string {
  switch (ref.kind) {
    case 'builtin':
      return ref.id;
    case 'custom':
      return `custom:${ref.model}/${ref.id}`;
    case 'arxiv':
      return `arxiv:${ref.id}`;
  }
}

/** The paper a key or an arXiv number names, or null when it is neither. */
export function parsePaperKey(key: string): PaperRef | null {
  const custom = /^custom:([^/]+)\/(.+)$/.exec(key);
  if (custom) {
    const [, model = '', id = ''] = custom;
    return SLUG.test(model) && SLUG.test(id) ? { kind: 'custom', model, id } : null;
  }
  const number = arxivId(key);
  if (number) return arxivPaper(number);
  return SLUG.test(key) ? { kind: 'builtin', id: key } : null;
}

/** A PDF to read: a paper, or a PDF file in the open folder. */
export type PdfSource = { kind: 'paper'; ref: PaperRef } | { kind: 'file'; path: string };

/** True for a well-formed paper reference, such as one sent from the window. */
export function isPaperRef(value: unknown): value is PaperRef {
  if (typeof value !== 'object' || value === null) return false;
  const ref = value as Record<string, unknown>;
  if (ref['kind'] === 'arxiv') return isArxivId(ref['id']);
  if (typeof ref['id'] !== 'string' || !SLUG.test(ref['id'])) return false;
  if (ref['kind'] === 'builtin') return true;
  return ref['kind'] === 'custom' && typeof ref['model'] === 'string' && SLUG.test(ref['model']);
}
