import { LANDMARK_MODELS, specFromConfig } from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { headSlots, mlpOuterRadius, towerLayout } from './layout';

const spec = (id: string) =>
  specFromConfig(LANDMARK_MODELS.find((model) => model.id === id)!.config);

describe('headSlots', () => {
  it('places one plate per head for multi-head attention', () => {
    const slots = headSlots(spec('openai-community/gpt2'), null);
    expect(slots).toHaveLength(12);
    expect(slots.every((slot) => slot.kind === 'query')).toBe(true);
  });

  it('adds a shared key/value plate per group for grouped-query attention', () => {
    const slots = headSlots(spec('HuggingFaceTB/SmolLM2-135M'), null);
    const queries = slots.filter((slot) => slot.kind === 'query');
    const kv = slots.filter((slot) => slot.kind === 'kv');
    expect(queries).toHaveLength(9);
    expect(kv).toHaveLength(3);
    expect(queries.map((slot) => slot.group)).toEqual([0, 0, 0, 1, 1, 1, 2, 2, 2]);
    // The shared plate sits at the middle of its group.
    expect(kv[1]?.angle).toBeCloseTo(queries[4]!.angle);
  });

  it('keeps every plate within one turn', () => {
    for (const model of LANDMARK_MODELS) {
      const slots = headSlots(specFromConfig(model.config), null);
      for (const slot of slots) {
        expect(slot.angle).toBeGreaterThan(0);
        expect(slot.angle).toBeLessThan(2 * Math.PI);
      }
    }
  });
});

describe('towerLayout', () => {
  it('stacks one block per layer', () => {
    const layout = towerLayout(spec('HuggingFaceTB/SmolLM2-360M'));
    expect(layout.blocks).toHaveLength(32);
    expect(layout.blocks[1]!.y).toBeGreaterThan(layout.blocks[0]!.y);
    expect(layout.top).toBeGreaterThan(layout.blocks[31]!.y);
    expect(layout.positions).toBeNull();
    expect(layout.output).toMatchObject({ kind: 'lm_head', tied: true });
  });

  it('puts attention and MLP at the same height for parallel residual blocks', () => {
    const block = towerLayout(spec('EleutherAI/pythia-160m')).blocks[0]!;
    expect(block.attention.y).toBe(block.mlp.y);
    const sequential = towerLayout(spec('openai-community/gpt2')).blocks[0]!;
    expect(sequential.mlp.y).toBeGreaterThan(sequential.attention.y);
  });

  it('draws three MLP matrices for gated MLPs', () => {
    expect(towerLayout(spec('Qwen/Qwen3-0.6B')).blocks[0]!.mlp.matrices).toEqual([
      'gate',
      'up',
      'down',
    ]);
    expect(towerLayout(spec('openai-community/gpt2')).blocks[0]!.mlp.matrices).toEqual([
      'up',
      'down',
    ]);
  });

  it('places norms after the sublayers in post-norm models', () => {
    const block = towerLayout(spec('google-bert/bert-base-uncased')).blocks[0]!;
    expect(block.norms[0]!.y).toBeGreaterThan(block.attention.y);
    const layout = towerLayout(spec('google-bert/bert-base-uncased'));
    expect(layout.output.kind).toBe('pooler');
    expect(layout.finalNorm).toBeNull();
  });

  it('marks local attention layers', () => {
    const blocks = towerLayout(spec('EleutherAI/gpt-neo-125m')).blocks;
    expect(blocks[0]!.attention.heads[0]!.window).toBeNull();
    expect(blocks[1]!.attention.heads[0]!.window).toBe(256);
  });

  it('widens the MLP ring with the expansion ratio', () => {
    expect(mlpOuterRadius(spec('openai-community/gpt2'))).toBeGreaterThan(
      mlpOuterRadius(spec('HuggingFaceTB/SmolLM2-135M')),
    );
  });
});
