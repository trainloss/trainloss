import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  activationLabel,
  attentionLabel,
  classifyTensor,
  countParameters,
  formatParameters,
  LANDMARK_MODELS,
  specFromConfig,
  summarizeTensors,
  type ModelConfig,
  type TensorEntry,
} from '../src';

interface Fixture {
  repo: string;
  config: ModelConfig;
  storedElements: number;
  tensors: [string, string, number[]][];
}

/** Tensor names and shapes read from each repository's safetensors headers. */
function fixture(name: string): { config: ModelConfig; tensors: TensorEntry[]; stored: number } {
  const data = JSON.parse(
    readFileSync(join(import.meta.dirname, 'fixtures', `${name}.json`), 'utf8'),
  ) as Fixture;
  return {
    config: data.config,
    stored: data.storedElements,
    tensors: data.tensors.map(([tensorName, dtype, shape]) => ({ name: tensorName, dtype, shape })),
  };
}

const FIXTURES = [
  'gpt2',
  'gpt-neo-125m',
  'pythia-160m',
  'bert-base-uncased',
  'smollm2-135m',
  'qwen2.5-0.5b',
  'qwen3-0.6b',
  'olmo-2-0425-1b',
  'openai-gpt',
];

describe('specFromConfig', () => {
  it('reads GPT-2 keys', () => {
    const spec = specFromConfig(fixture('gpt2').config);
    expect(spec).toMatchObject({
      hiddenSize: 768,
      layers: 12,
      heads: 12,
      kvHeads: 12,
      headDim: 64,
      intermediateSize: 3072,
      position: 'learned',
      tiedEmbeddings: true,
    });
    expect(activationLabel(spec)).toBe('GELU (tanh)');
    expect(attentionLabel(spec)).toBe('Multi-head');
  });

  it('reads grouped-query attention and gated MLPs', () => {
    const spec = specFromConfig(fixture('smollm2-135m').config);
    expect(spec).toMatchObject({
      heads: 9,
      kvHeads: 3,
      headDim: 64,
      mlp: 'gated',
      norm: 'rmsnorm',
    });
    expect(activationLabel(spec)).toBe('SwiGLU');
    expect(attentionLabel(spec)).toBe('Grouped-query');
  });

  it('reads local attention windows', () => {
    const spec = specFromConfig(fixture('gpt-neo-125m').config);
    expect(spec.attentionWindows.slice(0, 4)).toEqual([null, 256, null, 256]);
  });

  it('marks unknown model types', () => {
    const spec = specFromConfig({
      model_type: 'custom',
      vocab_size: 100,
      hidden_size: 64,
      num_hidden_layers: 2,
      num_attention_heads: 4,
    });
    expect(spec.recognized).toBe(false);
    expect(spec.intermediateSize).toBe(256);
  });

  it('does not take an encoder-decoder for one stack', () => {
    const t5 = {
      model_type: 't5',
      is_encoder_decoder: true,
      vocab_size: 32_128,
      d_model: 512,
      d_ff: 2048,
      num_layers: 6,
      num_heads: 8,
    };
    expect(() => specFromConfig(t5)).toThrow(/encoder-decoder/);
    expect(specFromConfig({ ...t5, is_encoder_decoder: false }).layers).toBe(6);
  });

  it('rejects configurations without the basics', () => {
    expect(() => specFromConfig({ model_type: 'gpt2' })).toThrow(/hidden size/);
  });
});

describe('countParameters', () => {
  it.each(FIXTURES)('matches the parameters stored in %s', (name) => {
    const { config, tensors } = fixture(name);
    const spec = specFromConfig(config);
    const stored = summarizeTensors(tensors, spec);
    const counted = countParameters(spec);
    // BERT checkpoints also store the pretraining heads, which the base model lacks.
    const pretrainingHeads = tensors
      .filter((tensor) => classifyTensor(tensor.name, spec).role === 'pretraining_head')
      .reduce((sum, tensor) => sum + tensor.shape.reduce((a, b) => a * b, 1), 0);
    expect(counted.total).toBe(stored.total - pretrainingHeads);
    expect(stored.components.other).toBe(0);
  });

  it('agrees with published totals', () => {
    const total = (id: string) => {
      const model = LANDMARK_MODELS.find((entry) => entry.id === id);
      return countParameters(specFromConfig(model!.config)).total;
    };
    expect(total('openai-community/gpt2')).toBe(124_439_808);
    expect(total('facebook/opt-125m')).toBe(125_239_296);
    expect(total('TinyLlama/TinyLlama_v1.1')).toBe(1_100_048_384);
  });

  it('separates embeddings from the rest', () => {
    const counts = countParameters(specFromConfig(fixture('gpt2').config));
    expect(counts.nonEmbedding).toBe(124_439_808 - 50257 * 768 - 1024 * 768);
    expect(counts.perLayer).toBe(7_087_872);
  });
});

describe('summarizeTensors', () => {
  it('excludes stored masks and the tied LM head copy', () => {
    const { config, tensors, stored } = fixture('qwen3-0.6b');
    const summary = summarizeTensors(tensors, specFromConfig(config));
    expect(summary.duplicates).toEqual(['lm_head.weight']);
    expect(summary.total).toBe(stored - 151936 * 1024);

    const neox = fixture('pythia-160m');
    const neoxSummary = summarizeTensors(neox.tensors, specFromConfig(neox.config));
    expect(neoxSummary.bufferElements).toBeGreaterThan(0);
    expect(neoxSummary.total + neoxSummary.bufferElements).toBe(neox.stored);
  });

  it('counts each block', () => {
    const { config, tensors } = fixture('smollm2-135m');
    const summary = summarizeTensors(tensors, specFromConfig(config));
    expect(summary.perLayer).toHaveLength(30);
    expect(new Set(summary.perLayer)).toEqual(new Set([3_540_096]));
  });
});

describe('classifyTensor', () => {
  it.each([
    ['h.3.attn.c_attn.weight', 'attention', 3, 'qkv'],
    ['h.3.mlp.c_proj.weight', 'mlp', 3, 'down'],
    ['h.3.attn.c_proj.bias', 'attention', 3, 'o'],
    ['model.layers.0.mlp.gate_proj.weight', 'mlp', 0, 'gate'],
    ['model.layers.0.input_layernorm.weight', 'norm', 0, 'attention_norm'],
    ['model.layers.0.post_attention_layernorm.weight', 'norm', 0, 'mlp_norm'],
    ['bert.encoder.layer.1.output.dense.weight', 'mlp', 1, 'down'],
    ['bert.encoder.layer.1.attention.output.dense.weight', 'attention', 1, 'o'],
    ['bert.encoder.layer.1.attention.output.LayerNorm.gamma', 'norm', 1, 'attention_norm'],
    ['bert.embeddings.LayerNorm.gamma', 'embedding', null, 'embedding_norm'],
    ['gpt_neox.layers.2.attention.query_key_value.weight', 'attention', 2, 'qkv'],
    ['gpt_neox.final_layer_norm.weight', 'norm', null, 'final_norm'],
    ['embed_out.weight', 'head', null, 'lm_head'],
    ['wpe.weight', 'embedding', null, 'position'],
  ])('%s', (name, component, layer, role) => {
    expect(classifyTensor(name)).toMatchObject({ component, layer, role });
  });

  it('places OLMo 2 norms after attention', () => {
    const spec = specFromConfig(fixture('olmo-2-0425-1b').config);
    expect(classifyTensor('model.layers.0.post_attention_layernorm.weight', spec).role).toBe(
      'attention_norm',
    );
  });
});

describe('formatParameters', () => {
  it('formats like model names', () => {
    expect(formatParameters(124_439_808)).toBe('124M');
    expect(formatParameters(1_100_048_384)).toBe('1.1B');
    expect(formatParameters(494_032_768)).toBe('494M');
    expect(formatParameters(9_500)).toBe('9.5K');
  });
});

describe('LANDMARK_MODELS', () => {
  it('has a valid specification for every model', () => {
    for (const model of LANDMARK_MODELS) {
      const spec = specFromConfig(model.config);
      expect(spec.recognized, model.id).toBe(true);
      expect(Number.isInteger(spec.headDim), model.id).toBe(true);
    }
  });
});

describe('GPT-1', () => {
  it('has a post-norm transformer specification', () => {
    const model = LANDMARK_MODELS.find((entry) => entry.id === 'openai-community/openai-gpt')!;
    const spec = specFromConfig(model.config);
    expect(spec).toMatchObject({
      recognized: true,
      normPlacement: 'post',
      finalNorm: false,
      tiedEmbeddings: true,
      contextLength: 512,
    });
    expect(countParameters(spec).total).toBe(116_534_784);
    const summary = summarizeTensors(fixture('openai-gpt').tensors, spec);
    expect(summary.total).toBe(116_534_784);
    expect(summary.components.other).toBe(0);
  });
});
