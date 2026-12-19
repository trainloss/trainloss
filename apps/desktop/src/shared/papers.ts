/** A paper TrainLoss can open: a built-in one, or one of a model entry's own papers. */
export type PaperRef =
  { kind: 'builtin'; id: string } | { kind: 'custom'; model: string; id: string };

const SLUG = /^[a-z0-9][a-z0-9-]{0,63}$/;

/**
 * The name a paper goes by in tools and tabs: its id for a built-in paper, and
 * `custom:<model>/<paper>` for a model entry's paper.
 */
export function paperKey(ref: PaperRef): string {
  return ref.kind === 'builtin' ? ref.id : `custom:${ref.model}/${ref.id}`;
}

/** The paper a key names, or null when it is not a paper key. */
export function parsePaperKey(key: string): PaperRef | null {
  const custom = /^custom:([^/]+)\/(.+)$/.exec(key);
  if (custom) {
    const [, model = '', id = ''] = custom;
    return SLUG.test(model) && SLUG.test(id) ? { kind: 'custom', model, id } : null;
  }
  return SLUG.test(key) ? { kind: 'builtin', id: key } : null;
}

/** A PDF to read: a paper, or a PDF file in the open folder. */
export type PdfSource = { kind: 'paper'; ref: PaperRef } | { kind: 'file'; path: string };

/** True for a well-formed paper reference, such as one sent from the window. */
export function isPaperRef(value: unknown): value is PaperRef {
  if (typeof value !== 'object' || value === null) return false;
  const ref = value as Record<string, unknown>;
  if (typeof ref['id'] !== 'string' || !SLUG.test(ref['id'])) return false;
  if (ref['kind'] === 'builtin') return true;
  return ref['kind'] === 'custom' && typeof ref['model'] === 'string' && SLUG.test(ref['model']);
}
