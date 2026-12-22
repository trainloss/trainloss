import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  blocksOf,
  networkFromTensors,
  orderModules,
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
    const blocks = (...paths: string[]) => [...new Set(blocksOf(paths))];
    expect(blocks('model.layers.3.self_attn.q_proj', 'model.layers.3.norm')).toEqual([
      'model.layers.3',
    ]);
    expect(blocks('layer1.0.conv1', 'layer1.0.downsample.0')).toEqual(['layer1.0']);
    expect(blocks('classifier')).toEqual([null]);
    // The blocks of a stage, with the norms that sit one level higher than the rest.
    const swin = [0, 1].flatMap((block) =>
      ['layernorm_before', 'attention.self.query', 'output.dense'].map(
        (part) => `encoder.layers.0.blocks.${block}.${part}`,
      ),
    );
    expect(blocks(...swin, 'encoder.layers.0.downsample.norm')).toEqual([
      'encoder.layers.0.blocks.0',
      'encoder.layers.0.blocks.1',
      'encoder.layers.0',
    ]);
  });

  it('keeps the numbered halves of a T5 block together', () => {
    const attention = ['q', 'k', 'v', 'o'];
    const halves = (stack: string, block: number, names: string[]) =>
      names.flatMap((name, half) => [
        `${stack}.block.${block}.layer.${half}.layer_norm`,
        ...(name === 'DenseReluDense' ? ['wi', 'wo'] : attention).map(
          (part) => `${stack}.block.${block}.layer.${half}.${name}.${part}`,
        ),
      ]);
    const paths = [0, 1].flatMap((block) => [
      ...halves('encoder', block, ['SelfAttention', 'DenseReluDense']),
      ...halves('decoder', block, ['SelfAttention', 'EncDecAttention', 'DenseReluDense']),
    ]);
    expect([...new Set(blocksOf(paths))].sort()).toEqual([
      'decoder.block.0',
      'decoder.block.1',
      'encoder.block.0',
      'encoder.block.1',
    ]);
  });

  it('orders modules by name', () => {
    expect(orderModules(['fc', 'layer4.2.conv3', 'layer1.0.bn1', 'layer1.0.conv1'])).toEqual([
      'layer1.0.conv1',
      'layer1.0.bn1',
      'layer4.2.conv3',
      'fc',
    ]);
  });

  it('puts the norm that closes a stack after its blocks', () => {
    const tensor = (name: string, ...shape: number[]) => ({ name, dtype: 'F32', shape });
    const order = (tensors: TensorEntry[]) =>
      networkFromTensors(tensors).modules.map((module) => module.path);
    expect(
      order([
        tensor('encoder.final_layer_norm.weight', 8),
        tensor('encoder.block.0.layer.0.SelfAttention.q.weight', 8, 8),
        tensor('encoder.block.0.layer.0.layer_norm.weight', 8),
        tensor('shared.weight', 100, 8),
      ]),
    ).toEqual([
      'shared',
      'encoder.block.0.layer.0.SelfAttention.q',
      'encoder.block.0.layer.0.layer_norm',
      'encoder.final_layer_norm',
    ]);
    // BART's is one of the norms of a block, and its other norm opens the stack.
    expect(
      order([
        tensor('encoder.layers.0.final_layer_norm.weight', 8),
        tensor('encoder.layers.0.fc1.weight', 32, 8),
        tensor('encoder.layernorm_embedding.weight', 8),
        tensor('encoder.layers.0.self_attn.q_proj.weight', 8, 8),
      ]),
    ).toEqual([
      'encoder.layernorm_embedding',
      'encoder.layers.0.self_attn.q_proj',
      'encoder.layers.0.final_layer_norm',
      'encoder.layers.0.fc1',
    ]);
  });
});
