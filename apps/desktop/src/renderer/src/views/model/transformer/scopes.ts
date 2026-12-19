import { visibleText, type ElementTarget, type FocusPart } from '@trainloss/viz';
import type { InferenceTrace } from '../inference';
import type { Matrix, ModelMatrix, Need, NormRole } from './detail';

/**
 * The parts of a transformer a pass can zoom into, from the whole model down to a single
 * number. Each part has its own input, steps and output, like the model as a whole.
 */
export type Scope =
  | { kind: 'model' }
  | { kind: 'embedding' }
  | { kind: 'layer'; layer: number }
  | { kind: 'norm'; layer: number; role: NormRole }
  | { kind: 'embeddingNorm' }
  | { kind: 'finalNorm' }
  | { kind: 'attention'; layer: number }
  | { kind: 'head'; layer: number; head: number }
  | { kind: 'mlp'; layer: number }
  | { kind: 'neuron'; layer: number; unit: number }
  | { kind: 'output' }
  /** One output number of a matrix, for the token at `token`. Layer -1 is outside the layers. */
  | { kind: 'weighted'; layer: number; matrix: Matrix | ModelMatrix; index: number; token: number }
  | { kind: 'score'; layer: number; head: number; key: number }
  | { kind: 'mix'; layer: number; head: number; dim: number }
  | { kind: 'logit'; rank: number };

export const MODEL: Scope = { kind: 'model' };

const MATRIX_NAMES: Record<Matrix | ModelMatrix, string> = {
  q: 'Query',
  k: 'Key',
  v: 'Value',
  o: 'Output projection',
  gate: 'Gate',
  up: 'Up',
  down: 'Down',
  embed: 'Embedding',
  position: 'Position',
  unembed: 'Score',
  projectIn: 'Projection in',
  projectOut: 'Projection out',
};

const NORM_NAMES: Record<NormRole, string> = {
  attention: 'Norm before attention',
  mlp: 'Norm before the MLP',
  attentionOut: 'Norm after attention',
  mlpOut: 'Norm after the MLP',
};

/** A token's text in quotes, with spaces and line breaks made visible. */
export function quote(text: string): string {
  return `“${visibleText(text)}”`;
}

export function tokenName(trace: InferenceTrace, position: number): string {
  return quote(trace.tokens[position]?.text ?? '');
}

/** The short name of a part, for the trail back up. */
export function scopeName(scope: Scope, trace: InferenceTrace | null): string {
  switch (scope.kind) {
    case 'model':
      return 'Model';
    case 'embedding':
      return 'Embedding';
    case 'layer':
      return `Layer ${scope.layer + 1}`;
    case 'norm':
      return NORM_NAMES[scope.role];
    case 'embeddingNorm':
      return 'Embedding norm';
    case 'finalNorm':
      return 'Final norm';
    case 'attention':
      return 'Attention';
    case 'head':
      return `Head ${scope.head + 1}`;
    case 'mlp':
      return 'MLP';
    case 'neuron':
      return `Unit ${scope.unit + 1}`;
    case 'output':
      return 'Next token';
    case 'weighted': {
      const name = MATRIX_NAMES[scope.matrix];
      const of =
        trace && (scope.matrix === 'k' || scope.matrix === 'v')
          ? ` of ${tokenName(trace, scope.token)}`
          : '';
      return `${name} number ${scope.index + 1}${of}`;
    }
    case 'score':
      return `Score of ${trace ? tokenName(trace, scope.key) : `token ${scope.key + 1}`}`;
    case 'mix':
      return `Mixed number ${scope.dim + 1}`;
    case 'logit': {
      const id = trace?.next?.[scope.rank]?.id;
      return id !== undefined && trace ? `Score of ${quote(trace.texts.get(id) ?? '')}` : 'Score';
    }
  }
}

/** The layer a part sits in, or null outside the layers. */
export function scopeLayer(scope: Scope): number | null {
  return 'layer' in scope && scope.layer >= 0 ? scope.layer : null;
}

/** What a part reads from the engine before its numbers can be written out. */
export function scopeNeeds(
  scope: Scope,
  position: number,
  trace: InferenceTrace,
  modelStep: number | null,
  mlp: { intermediate: number; gated: boolean },
): Need[] {
  const { intermediate } = mlp;
  const last = trace.tokens.length - 1;
  switch (scope.kind) {
    case 'model': {
      if (modelStep === null || modelStep <= 0) return [];
      if (modelStep === 1) return [{ kind: 'embedding', position }];
      const layer = modelStep - 2;
      if (layer < trace.layerCount) return [{ kind: 'layer', layer, position }];
      return trace.next ? [{ kind: 'output' }] : [];
    }
    case 'embedding':
    case 'embeddingNorm':
      return [{ kind: 'embedding', position }];
    case 'output':
    case 'finalNorm':
      return [{ kind: 'output' }];
    case 'logit': {
      const id = trace.next?.[scope.rank]?.id ?? 0;
      return [
        { kind: 'output' },
        { kind: 'weights', layer: -1, matrix: 'unembed', index: id, axis: 'row' },
      ];
    }
    case 'neuron': {
      const unit = Math.min(scope.unit, intermediate - 1);
      return [
        { kind: 'layer', layer: scope.layer, position },
        // A plain MLP has no gate to read.
        ...(mlp.gated
          ? [
              {
                kind: 'weights',
                layer: scope.layer,
                matrix: 'gate',
                index: unit,
                axis: 'row',
              } as const,
            ]
          : []),
        { kind: 'weights', layer: scope.layer, matrix: 'up', index: unit, axis: 'row' },
        { kind: 'weights', layer: scope.layer, matrix: 'down', index: unit, axis: 'column' },
      ];
    }
    case 'weighted': {
      const needs: Need[] = [
        {
          kind: 'weights',
          layer: scope.layer,
          matrix: scope.matrix,
          index: scope.index,
          axis: 'row',
        },
      ];
      if (scope.matrix === 'projectIn') needs.push({ kind: 'embedding', position });
      else if (scope.matrix === 'projectOut' || scope.matrix === 'unembed')
        needs.push({ kind: 'output' });
      else
        needs.push({
          kind: 'layer',
          layer: scope.layer,
          position: scope.layer >= 0 ? position : last,
        });
      return needs;
    }
    default:
      return [{ kind: 'layer', layer: scope.layer, position }];
  }
}

/** The viz role of a norm: the one before (or after) attention, or the MLP's. */
export function vizRole(role: NormRole): 'attention' | 'mlp' {
  return role === 'attention' || role === 'attentionOut' ? 'attention' : 'mlp';
}

/** What stays on screen while a part is looked at alone; null shows the whole model. */
export function scopeKeep(scope: Scope): FocusPart[] | null {
  switch (scope.kind) {
    case 'model':
      return null;
    case 'embedding':
    case 'embeddingNorm':
      return [{ kind: 'embedding' }];
    case 'output':
    case 'finalNorm':
    case 'logit':
      return [{ kind: 'output' }];
    case 'layer':
      return [{ kind: 'layer', layer: scope.layer }];
    case 'norm':
      return [{ kind: 'norm', layer: scope.layer, role: vizRole(scope.role) }];
    case 'attention':
      return [{ kind: 'heads', layer: scope.layer }];
    case 'head':
    case 'score':
    case 'mix':
      return [{ kind: 'heads', layer: scope.layer, head: scope.head }];
    case 'mlp':
    case 'neuron':
      return [{ kind: 'mlp', layer: scope.layer }];
    case 'weighted':
      if (scope.layer < 0)
        return scope.matrix === 'projectIn' ? [{ kind: 'embedding' }] : [{ kind: 'output' }];
      if (scope.matrix === 'gate' || scope.matrix === 'up' || scope.matrix === 'down')
        return [{ kind: 'mlp', layer: scope.layer }];
      return [{ kind: 'heads', layer: scope.layer }];
  }
}

/**
 * The part a click in the 3D view opens, one level below the part being looked at, or
 * null when the click is not inside it. `point` is the drawn MLP unit that was hit.
 */
export function clickedScope(
  scope: Scope,
  target: ElementTarget,
  point: number | null,
  context: {
    layers: number;
    heads: number;
    kvHeads: number;
    intermediate: number;
    pointsPerLayer: number;
    normRoles: (layer: number) => NormRole[];
  },
): Scope | null {
  const layer = target.layer;
  switch (scope.kind) {
    case 'model':
      if (target.kind === 'embedding' || target.kind === 'positions') return { kind: 'embedding' };
      if (target.kind === 'output' || target.kind === 'final_norm') return { kind: 'output' };
      if (layer !== null && layer < context.layers) return { kind: 'layer', layer };
      return null;
    case 'layer': {
      if (layer !== scope.layer) return null;
      if (target.kind === 'head' || target.kind === 'kv') return { kind: 'attention', layer };
      if (target.kind === 'mlp' || target.kind === 'mlp_matrix') return { kind: 'mlp', layer };
      if (target.kind === 'norm') {
        const role = context
          .normRoles(layer)
          .find((entry) => vizRole(entry) === (target.part === 'mlp' ? 'mlp' : 'attention'));
        return role ? { kind: 'norm', layer, role } : null;
      }
      return null;
    }
    case 'attention': {
      if (layer !== scope.layer || target.index === null) return null;
      if (target.kind === 'head') return { kind: 'head', layer, head: target.index };
      if (target.kind === 'kv') {
        // A key/value head opens the first query head that reads it.
        const group = Math.max(1, context.heads / Math.max(1, context.kvHeads));
        return { kind: 'head', layer, head: target.index * group };
      }
      return null;
    }
    case 'mlp': {
      if (layer !== scope.layer || target.kind !== 'mlp' || point === null) return null;
      const unit = Math.floor((point * context.intermediate) / Math.max(1, context.pointsPerLayer));
      return { kind: 'neuron', layer, unit: Math.min(unit, context.intermediate - 1) };
    }
    case 'output':
      if (target.kind === 'final_norm') return { kind: 'finalNorm' };
      return null;
    default:
      return null;
  }
}

/** The drawn MLP point that stands for a unit. */
export function pointOf(unit: number, intermediate: number, pointsPerLayer: number): number {
  return Math.min(
    pointsPerLayer - 1,
    Math.floor((unit * pointsPerLayer) / Math.max(1, intermediate)),
  );
}
