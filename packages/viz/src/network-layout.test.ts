import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkFromTensors,
  type TensorEntry,
} from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { checkpointLayout, mapSide, sequenceLayout, unitPositions } from './network-layout';

const layoutOf = (id: string) =>
  sequenceLayout(analyzeNetwork(NETWORK_LANDMARKS.find((model) => model.id === id)!.network));

describe('sequenceLayout', () => {
  it('lays every landmark out left to right with a target for each layer', () => {
    for (const model of NETWORK_LANDMARKS) {
      const layout = sequenceLayout(analyzeNetwork(model.network));
      const count = model.network.layers.length;
      expect(layout.centers, model.id).toHaveLength(count);
      for (let layer = 1; layer < count; layer += 1) {
        expect(layout.centers[layer]!, model.id).toBeGreaterThan(layout.centers[layer - 1]!);
      }
      const hitLayers = new Set(layout.hits.map((hit) => hit.layer));
      expect(hitLayers.size, model.id).toBe(count);
      expect(
        layout.labels.filter((label) => label.kind === 'layer'),
        model.id,
      ).toHaveLength(count);
      for (const hit of layout.hits) {
        for (const value of [...hit.center, ...hit.size]) expect(Number.isFinite(value)).toBe(true);
      }
    }
  });

  it('draws one photocell per sensor of the Mark I', () => {
    const layout = layoutOf('mark-i-perceptron');
    const input = layout.points.find((set) => set.layer === 0)!;
    expect(input.positions.length / 3).toBe(400);
    // The plugboard wiring is drawn as random lines into the association units.
    expect(layout.segments.some((segment) => segment.layer === 1 && segment.faint)).toBe(true);
  });

  it('gives multi-part layers one target per part', () => {
    const resnet = layoutOf('resnet-50');
    const stage = resnet.hits.filter((hit) => hit.layer === 4);
    expect(stage.map((hit) => hit.part)).toEqual([0, 1, 2]);
    const transformer = layoutOf('transformer');
    expect(transformer.hits.filter((hit) => hit.layer === 3)).toHaveLength(6);
    // The decoder attends to the encoder from every layer.
    const cross = transformer.segments.filter((segment) => segment.tone === 'cross');
    expect(new Set(cross.map((segment) => segment.part)).size).toBe(6);
    expect(transformer.labels.filter((label) => label.kind === 'group').map((l) => l.text)).toEqual(
      ['Encoder', 'Decoder'],
    );
  });

  it('sizes maps and units within the view', () => {
    expect(mapSide(1)).toBeCloseTo(0.55);
    expect(mapSide(224)).toBeLessThan(3.5);
    expect(unitPositions(8, 0, 1)).toHaveLength(8);
    expect(unitPositions(4096, 0, 3)).toHaveLength(1024);
  });
});

describe('checkpointLayout', () => {
  it('puts each block in its own column', () => {
    // A small ResNet in the Hugging Face naming: two stages of two blocks.
    const tensors: TensorEntry[] = [
      { name: 'resnet.embedder.convolution.weight', dtype: 'F32', shape: [8, 3, 7, 7] },
      { name: 'resnet.embedder.normalization.weight', dtype: 'F32', shape: [8] },
      { name: 'classifier.1.weight', dtype: 'F32', shape: [10, 16] },
    ];
    for (const stage of [0, 1]) {
      for (const block of [0, 1]) {
        for (const conv of [0, 1, 2]) {
          const prefix = `resnet.encoder.stages.${stage}.layers.${block}.layer.${conv}`;
          tensors.push(
            { name: `${prefix}.convolution.weight`, dtype: 'F32', shape: [16, 8, 3, 3] },
            { name: `${prefix}.normalization.weight`, dtype: 'F32', shape: [16] },
            { name: `${prefix}.normalization.running_mean`, dtype: 'F32', shape: [16] },
          );
        }
      }
    }
    const network = networkFromTensors(tensors);
    const layout = checkpointLayout(network);
    expect(layout.centers).toHaveLength(network.modules.length);
    expect(layout.hits).toHaveLength(network.modules.length);
    const groups = layout.labels.filter((label) => label.kind === 'group');
    expect(groups.map((label) => label.text)).toEqual([
      'stages.0.layers.0',
      '1',
      'stages.1.layers.0',
      '1',
    ]);
    const names = layout.labels.filter((label) => label.kind === 'layer').map((l) => l.text);
    expect(names).toEqual(['embedder.convolution', 'normalization', 'classifier.1']);
    // The classifier comes last, after every block.
    const classifier = network.modules.findIndex((module) => module.path === 'classifier.1');
    expect(classifier).toBe(network.modules.length - 1);
    expect(layout.centers[classifier]).toBe(Math.max(...layout.centers));
  });
});
