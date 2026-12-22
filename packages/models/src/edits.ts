import { analyzeNetwork, type NetworkLayer, type NetworkSpec } from './network';
import type { Ablations } from './sim/run';

/**
 * Changes to a network's layers made in the Edit view, kept consistent: an embedding
 * table shared by another layer changes with it, and a connection table that no longer
 * fits is dropped so the layer reads every map.
 */

export type LayerPatch = Partial<Record<string, unknown>>;

const KIND_NAMES: Record<NetworkLayer['kind'], string> = {
  input: 'input',
  conv: 'convolution',
  pool: 'pooling layer',
  'global-pool': 'global pooling layer',
  norm: 'normalization',
  dense: 'fully connected layer',
  embedding: 'embedding',
  recurrent: 'recurrent layer',
  residual: 'residual stage',
  transformer: 'transformer stack',
};

/** Fields of each kind that the Edit view offers, with their labels. */
export const EDITABLE_FIELDS: Record<NetworkLayer['kind'], { key: string; label: string }[]> = {
  input: [{ key: 'shape', label: 'Shape' }],
  conv: [
    { key: 'filters', label: 'Filters' },
    { key: 'kernel', label: 'Kernel' },
    { key: 'stride', label: 'Stride' },
    { key: 'padding', label: 'Padding' },
    { key: 'activation', label: 'Activation' },
    { key: 'bias', label: 'Bias' },
  ],
  pool: [
    { key: 'op', label: 'Operation' },
    { key: 'size', label: 'Window' },
    { key: 'stride', label: 'Stride' },
    { key: 'activation', label: 'Activation' },
  ],
  'global-pool': [],
  norm: [
    { key: 'op', label: 'Kind' },
    { key: 'activation', label: 'Activation' },
  ],
  dense: [
    { key: 'units', label: 'Units' },
    { key: 'activation', label: 'Activation' },
    { key: 'bias', label: 'Bias' },
  ],
  embedding: [
    { key: 'vocab', label: 'Vocabulary' },
    { key: 'width', label: 'Width' },
  ],
  recurrent: [
    { key: 'cell', label: 'Cell' },
    { key: 'units', label: 'Units' },
    { key: 'layers', label: 'Stacked layers' },
  ],
  residual: [
    { key: 'blocks', label: 'Blocks' },
    { key: 'width', label: 'Width' },
    { key: 'expansion', label: 'Expansion' },
    { key: 'stride', label: 'Stride' },
  ],
  transformer: [
    { key: 'layers', label: 'Layers' },
    { key: 'heads', label: 'Heads' },
    { key: 'ffn', label: 'Feed-forward width' },
    { key: 'norm', label: 'Norm placement' },
  ],
};

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

/** Whether two layers are the same but for what is written about them. */
export function sameLayer(a: NetworkLayer, b: NetworkLayer): boolean {
  const settings = (layer: NetworkLayer) =>
    JSON.stringify(Object.entries({ ...layer, note: undefined }).sort());
  return settings(a) === settings(b);
}

/**
 * Applies a patch to one layer and keeps layers that depend on it consistent. The layer's
 * note describes the published design, so it goes once the layer is another one.
 */
export function patchLayer(spec: NetworkSpec, index: number, patch: LayerPatch): NetworkSpec {
  const next = clone(spec);
  const layer = next.layers[index]!;
  Object.assign(layer, patch);
  if (!sameLayer(layer, spec.layers[index]!)) delete layer.note;
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined) delete (layer as unknown as Record<string, unknown>)[key];
  }
  if (layer.kind === 'conv' && ('filters' in patch || 'groups' in patch)) {
    // A hand-made connection table only fits the filter count it was written for.
    if (layer.table && layer.table.length !== layer.filters) delete layer.table;
    if (Array.isArray(layer.inputsPerFilter) && layer.inputsPerFilter.length !== layer.filters) {
      delete layer.inputsPerFilter;
    }
  }
  if (layer.kind === 'embedding' && ('vocab' in patch || 'width' in patch)) {
    for (const other of next.layers) {
      if (other.kind === 'embedding' && other.shares === layer.name) {
        other.vocab = layer.vocab;
        other.width = layer.width;
      }
      if (other.kind === 'dense' && other.shares === layer.name) other.units = layer.vocab;
    }
    // A layer sharing a table follows it; editing the sharer edits the table.
    if (layer.shares) {
      const source = next.layers.find((other) => other.name === layer.shares);
      if (source?.kind === 'embedding') {
        return patchLayer(next, next.layers.indexOf(source), {
          vocab: layer.vocab,
          width: layer.width,
        });
      }
    }
  }
  return next;
}

/**
 * Puts back the connections a convolution was published with once it has the filter count
 * they were made for. They stay away when the layer before it lacks a map they read.
 */
export function restoreConnections(
  spec: NetworkSpec,
  index: number,
  published: NetworkSpec,
): NetworkSpec {
  const layer = spec.layers[index];
  const original = published.layers.find((other) => other.name === layer?.name);
  if (layer?.kind !== 'conv' || original?.kind !== 'conv') return spec;
  if (layer.filters !== original.filters) return spec;
  const { table, inputsPerFilter } = original;
  if (!table && !inputsPerFilter) return spec;
  const next = clone(spec);
  Object.assign(next.layers[index]!, clone({ table, inputsPerFilter }));
  try {
    analyzeNetwork(next);
    return next;
  } catch {
    return spec;
  }
}

/** Removes a layer; layers that shared its table get their own. */
export function removeLayer(spec: NetworkSpec, index: number): NetworkSpec {
  const next = clone(spec);
  const [removed] = next.layers.splice(index, 1);
  if (!removed) return next;
  for (const layer of next.layers) {
    if ('shares' in layer && layer.shares === removed.name) delete layer.shares;
    if (layer.kind === 'recurrent' && layer.state === removed.name) delete layer.state;
  }
  return next;
}

function uniqueName(spec: NetworkSpec, base: string): string {
  const names = new Set(spec.layers.map((layer) => layer.name));
  if (!names.has(base)) return base;
  for (let n = 2; ; n += 1) if (!names.has(`${base} ${n}`)) return `${base} ${n}`;
}

export type InsertKind = 'conv' | 'pool' | 'norm' | 'dense';

export const INSERT_KINDS: { kind: InsertKind; label: string }[] = [
  { kind: 'conv', label: 'Convolution' },
  { kind: 'pool', label: 'Max pooling' },
  { kind: 'norm', label: 'Batch norm' },
  { kind: 'dense', label: 'Fully connected' },
];

/** Inserts a new layer after `index`, sized to keep the shapes it can. */
export function insertLayer(
  spec: NetworkSpec,
  index: number,
  kind: InsertKind,
  channels: number | null,
): NetworkSpec {
  const next = clone(spec);
  const group = next.layers[index]?.group;
  let layer: NetworkLayer;
  switch (kind) {
    case 'conv':
      layer = {
        kind: 'conv',
        name: uniqueName(next, 'conv_new'),
        filters: channels ?? 16,
        kernel: 3,
        padding: 1,
        activation: 'relu',
      };
      break;
    case 'pool':
      layer = { kind: 'pool', name: uniqueName(next, 'pool_new'), op: 'max', size: 2 };
      break;
    case 'norm':
      layer = { kind: 'norm', name: uniqueName(next, 'norm_new'), op: 'batch' };
      break;
    case 'dense':
      layer = { kind: 'dense', name: uniqueName(next, 'fc_new'), units: 64, activation: 'relu' };
      break;
  }
  if (group) layer.group = group;
  next.layers.splice(index + 1, 0, layer);
  return next;
}

function describeValue(key: string, value: unknown): string {
  if (value === undefined) {
    if (key === 'activation') return 'none';
    if (key === 'bias') return 'the default';
    if (key === 'stride') return '1';
    if (key === 'padding') return '0';
    return 'the default';
  }
  if (Array.isArray(value)) return value.join(' × ');
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  return String(value);
}

/** The differences between the published design and the edited one, in words. */
export function describeChanges(original: NetworkSpec, edited: NetworkSpec): string[] {
  const changes: string[] = [];
  const before = new Map(original.layers.map((layer) => [layer.name, layer]));
  const after = new Map(edited.layers.map((layer) => [layer.name, layer]));
  for (const layer of original.layers) {
    if (!after.has(layer.name)) changes.push(`Removed ${layer.name} (${KIND_NAMES[layer.kind]})`);
  }
  edited.layers.forEach((layer, index) => {
    const old = before.get(layer.name);
    if (!old) {
      const previous = edited.layers[index - 1];
      changes.push(
        `Added ${layer.name} (${KIND_NAMES[layer.kind]})${previous ? ` after ${previous.name}` : ''}`,
      );
      return;
    }
    if (old.kind !== layer.kind) {
      changes.push(
        `${layer.name} is a ${KIND_NAMES[layer.kind]} instead of a ${KIND_NAMES[old.kind]}`,
      );
      return;
    }
    const keys = new Set([...Object.keys(old), ...Object.keys(layer)]);
    for (const key of keys) {
      if (key === 'note' || key === 'group' || key === 'description' || key === 'name') continue;
      const a = (old as unknown as Record<string, unknown>)[key];
      const b = (layer as unknown as Record<string, unknown>)[key];
      if (JSON.stringify(a) === JSON.stringify(b)) continue;
      if (key === 'table' || key === 'inputsPerFilter') {
        if (b === undefined)
          changes.push(
            `${layer.name} reads every input map instead of the paper’s connection table`,
          );
        continue;
      }
      const label =
        EDITABLE_FIELDS[layer.kind].find((field) => field.key === key)?.label.toLowerCase() ?? key;
      changes.push(
        `${layer.name}: ${label} ${describeValue(key, b)} instead of ${describeValue(key, a)}`,
      );
    }
  });
  return changes;
}

/** Ablations in words, for the notebook and the Edit view. */
export function describeAblations(
  ablations: Ablations,
  headSteps: ReadonlySet<string> = new Set(),
): string[] {
  const lines = ablations.skipped.map(
    (id) => `${id.replace('#', ' part ')} is skipped: it passes its input through`,
  );
  for (const [id, units] of Object.entries(ablations.silenced)) {
    if (!units.length) continue;
    const one = units.length === 1;
    const noun = headSteps.has(id)
      ? one
        ? 'attention head'
        : 'attention heads'
      : one
        ? 'unit'
        : 'units';
    lines.push(
      `${id.replace('#', ' part ')}: ${noun} ${units.map((unit) => unit + 1).join(', ')} ${one ? 'is' : 'are'} switched off`,
    );
  }
  return lines;
}

/** Ablations that still fit an edited network: steps that exist and units in range. */
export function fitAblations(ablations: Ablations, stepIds: ReadonlySet<string>): Ablations {
  return {
    skipped: ablations.skipped.filter((id) => stepIds.has(id)),
    silenced: Object.fromEntries(
      Object.entries(ablations.silenced).filter(([id, units]) => stepIds.has(id) && units.length),
    ),
  };
}
