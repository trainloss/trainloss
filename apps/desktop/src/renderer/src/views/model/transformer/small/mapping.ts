import type { FocusPart } from '@trainloss/viz';
import type { TransformerAblations } from '../../../../state/model-edits';
import type { Scope } from '../scopes';
import type { Ablation } from './model';

/**
 * Between the full model, which the 3D view draws, and the small one, which the
 * calculation is written with: both have the same layers, but the small one has fewer
 * heads, so each of its heads stands for a run of the full model's.
 */

/** The small-model head that stands for a full-model head. */
export function smallHead(head: number, heads: number, smallHeads: number): number {
  return Math.min(smallHeads - 1, Math.floor((head * smallHeads) / Math.max(1, heads)));
}

/**
 * The full model's switched-off parts, for the small model: the same layers skipped, and
 * a small head off when every full-model head it stands for is off.
 */
export function smallAblation(
  ablations: TransformerAblations,
  heads: number,
  smallHeads: number,
): Ablation {
  const off = new Map<number, Set<number>>();
  for (const [layer, list] of Object.entries(ablations.heads)) {
    const silenced = new Set(list);
    const small = new Set<number>();
    for (let s = 0; s < smallHeads; s += 1) {
      const covered = Array.from({ length: heads }, (_, head) => head).filter(
        (head) => smallHead(head, heads, smallHeads) === s,
      );
      if (covered.length && covered.every((head) => silenced.has(head))) small.add(s);
    }
    if (small.size) off.set(Number(layer), small);
  }
  return { skip: new Set(ablations.skip), heads: off };
}

/** A part opened from the 3D view, with its head made the small model's. */
export function toSmallScope(scope: Scope, heads: number, smallHeads: number): Scope {
  return 'head' in scope ? { ...scope, head: smallHead(scope.head, heads, smallHeads) } : scope;
}

/**
 * What a small-model step lights, in the full model the 3D view draws: one small head
 * stands for several full ones, so a head lights its whole layer's heads.
 */
export function toFullParts(parts: FocusPart[], heads: number, smallHeads: number): FocusPart[] {
  if (heads === smallHeads) return parts;
  return parts.map((part) => {
    if (part.kind !== 'heads' || part.head === undefined) return part;
    const { head: _head, ...rest } = part;
    return rest;
  });
}
