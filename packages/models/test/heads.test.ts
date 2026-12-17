import { describe, expect, it } from 'vitest';
import {
  bucketRms,
  headSquares,
  LANDMARK_MODELS,
  mlpSquares,
  specFromConfig,
  unitRequests,
  type TensorEntry,
} from '../src';

const spec = (id: string) =>
  specFromConfig(LANDMARK_MODELS.find((model) => model.id === id)!.config);

const entry = (name: string, shape: number[]): TensorEntry => ({ name, shape, dtype: 'F32' });

describe('unitRequests', () => {
  it('reads Llama projections by output row and the output projection by column', () => {
    const smol = spec('HuggingFaceTB/SmolLM2-135M');
    const requests = unitRequests(
      smol,
      [
        entry('model.layers.2.self_attn.q_proj.weight', [576, 576]),
        entry('model.layers.2.self_attn.o_proj.weight', [576, 576]),
        entry('model.layers.2.mlp.up_proj.weight', [1536, 576]),
        entry('model.layers.2.mlp.down_proj.weight', [576, 1536]),
        entry('model.layers.3.self_attn.q_proj.weight', [576, 576]),
      ],
      2,
    );
    expect(requests).toEqual([
      { name: 'model.layers.2.self_attn.q_proj.weight', role: 'q', axis: 0 },
      { name: 'model.layers.2.self_attn.o_proj.weight', role: 'o', axis: 1 },
      { name: 'model.layers.2.mlp.up_proj.weight', role: 'up', axis: 0 },
    ]);
  });

  it('flips axes for GPT-2 Conv1D weights', () => {
    const gpt2 = spec('openai-community/gpt2');
    const requests = unitRequests(
      gpt2,
      [
        entry('h.0.attn.c_attn.weight', [768, 2304]),
        entry('h.0.attn.c_attn.bias', [2304]),
        entry('h.0.attn.c_proj.weight', [768, 768]),
        entry('h.0.mlp.c_fc.weight', [768, 3072]),
      ],
      0,
    );
    expect(requests.map((request) => [request.role, request.axis])).toEqual([
      ['qkv', 1],
      ['o', 0],
      ['up', 1],
    ]);
  });
});

describe('headSquares', () => {
  it('splits separate projections by head', () => {
    const smol = spec('HuggingFaceTB/SmolLM2-135M');
    const q = new Float32Array(576).fill(0);
    q.fill(1, 64, 128); // head 1 only
    const k = new Float32Array(192).fill(2);
    const { query, kv } = headSquares(smol, [
      { role: 'q', norms: q },
      { role: 'k', norms: k },
    ]);
    expect(Array.from(query.slice(0, 3))).toEqual([0, 64, 0]);
    expect(Array.from(kv)).toEqual([256, 256, 256]);
  });

  it('reads interleaved GPT-NeoX query, key and value rows', () => {
    const neox = spec('EleutherAI/pythia-160m');
    const norms = new Float32Array(3 * 768).fill(0);
    // Head 2 occupies rows 384..575: query, then key, then value.
    norms.fill(1, 384, 448);
    norms.fill(2, 448, 512);
    const { query, kv } = headSquares(neox, [{ role: 'qkv', norms }]);
    expect(query[2]).toBe(64);
    expect(kv[2]).toBe(256);
    expect(query[1]).toBe(0);
  });

  it('reads GPT-2 query, key and value blocks side by side', () => {
    const gpt2 = spec('openai-community/gpt2');
    const norms = new Float32Array(3 * 768).fill(0);
    norms.fill(1, 768 + 64, 768 + 128); // key, head 1
    const { query, kv } = headSquares(gpt2, [{ role: 'qkv', norms }]);
    expect(kv[1]).toBe(64);
    expect(query[1]).toBe(0);
  });
});

describe('mlpSquares and bucketRms', () => {
  it('adds gate and up norms per unit', () => {
    const smol = spec('HuggingFaceTB/SmolLM2-135M');
    const squares = mlpSquares(smol, [
      { role: 'up', norms: new Float32Array(1536).fill(3) },
      { role: 'gate', norms: new Float32Array(1536).fill(4) },
    ]);
    expect(squares[0]).toBe(25);
    expect(Array.from(bucketRms(squares, 4))).toEqual([5, 5, 5, 5]);
  });
});
