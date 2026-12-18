import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  blockOf,
  compareModulePaths,
  networkFromTensors,
  summarizeTensors,
  type TensorEntry,
} from '../src';

function fixtureTensors(name: string): TensorEntry[] {
  const data = JSON.parse(
    readFileSync(join(import.meta.dirname, 'fixtures', `${name}.json`), 'utf8'),
  ) as { tensors: [string, string, number[]][] };
  return data.tensors.map(([tensorName, dtype, shape]) => ({ name: tensorName, dtype, shape }));
}

describe('networkFromTensors', () => {
  it('counts the parameters of a ResNet checkpoint without its batch norm statistics', () => {
    const tensors = fixtureTensors('resnet-50');
    const network = networkFromTensors(tensors);
    expect(network.total).toBe(25_557_032);
    expect(network.total + network.bufferElements).toBe(summarizeTensors(tensors).total);
  });

  it('orders the modules of a ResNet checkpoint', () => {
    const network = networkFromTensors(fixtureTensors('resnet-50'));
    const paths = network.modules.map((module) => module.path);
    expect(paths[0]).toBe('resnet.embedder.embedder.convolution');
    expect(paths[paths.length - 1]).toBe('classifier.1');
    expect(paths.indexOf('resnet.encoder.stages.1.layers.0.layer.0.convolution')).toBeGreaterThan(
      paths.indexOf('resnet.encoder.stages.0.layers.2.layer.2.normalization'),
    );
    const first = network.modules[0]!;
    expect(first).toMatchObject({ role: 'convolution', outputs: 64, inputs: 3, kernel: [7, 7] });
    expect(network.modules[1]!.role).toBe('norm');
    expect(network.modules[2]!.block).toBe('resnet.encoder.stages.0.layers.0');
    expect(network.bufferElements).toBeGreaterThan(0);
    expect(network.components.convolution + network.components.norm).toBe(
      network.total - network.components.dense,
    );
  });

  it('orders transformer blocks and groups their parts', () => {
    const network = networkFromTensors(fixtureTensors('smollm2-135m'));
    const paths = network.modules.map((module) => module.path);
    expect(paths.slice(0, 10)).toEqual([
      'model.embed_tokens',
      'model.layers.0.input_layernorm',
      'model.layers.0.self_attn.q_proj',
      'model.layers.0.self_attn.k_proj',
      'model.layers.0.self_attn.v_proj',
      'model.layers.0.self_attn.o_proj',
      'model.layers.0.post_attention_layernorm',
      'model.layers.0.mlp.gate_proj',
      'model.layers.0.mlp.up_proj',
      'model.layers.0.mlp.down_proj',
    ]);
    expect(paths[paths.length - 1]).toBe('model.norm');
    expect(paths.indexOf('model.layers.10.input_layernorm')).toBeGreaterThan(
      paths.indexOf('model.layers.9.mlp.down_proj'),
    );
    expect(network.modules[0]!.role).toBe('embedding');
    expect(network.modules[2]!).toMatchObject({ role: 'dense', part: 'attention' });
    expect(network.components.mlp).toBeGreaterThan(network.components.attention);
  });

  it('reads recurrent layers', () => {
    const network = networkFromTensors([
      { name: 'encoder.weight', dtype: 'F32', shape: [1000, 64] },
      { name: 'rnn.weight_ih_l0', dtype: 'F32', shape: [512, 64] },
      { name: 'rnn.weight_hh_l0', dtype: 'F32', shape: [512, 128] },
      { name: 'rnn.bias_ih_l0', dtype: 'F32', shape: [512] },
      { name: 'rnn.weight_ih_l1', dtype: 'F32', shape: [512, 128] },
      { name: 'rnn.weight_hh_l1', dtype: 'F32', shape: [512, 128] },
      { name: 'decoder.weight', dtype: 'F32', shape: [1000, 128] },
    ]);
    const rnn = network.modules.find((module) => module.path === 'rnn')!;
    expect(rnn.recurrent).toEqual({ layers: 2, gates: 4, units: 128 });
    expect(network.modules.map((module) => module.path)).toEqual(['encoder', 'rnn', 'decoder']);
  });

  it('finds the repeated block of a module', () => {
    expect(blockOf('model.layers.3.self_attn.q_proj')).toBe('model.layers.3');
    expect(blockOf('resnet.encoder.stages.0.layers.1.layer.2.convolution')).toBe(
      'resnet.encoder.stages.0.layers.1',
    );
    expect(blockOf('layer1.0.downsample.0')).toBe('layer1.0');
    expect(blockOf('classifier')).toBeNull();
    expect(compareModulePaths('layer1.0.conv1', 'layer1.0.bn1')).toBeLessThan(0);
    expect(compareModulePaths('fc', 'layer4.2.conv3')).toBeGreaterThan(0);
  });
});
