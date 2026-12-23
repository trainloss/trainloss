import { LANDMARK_MODELS } from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import type { HubModelDetails } from '@shared/hub';
import { modelAbilities, readSpec } from './abilities';

const GPT2 = LANDMARK_MODELS.find((model) => model.id === 'openai-community/gpt2')!.config;

function details(changes: Partial<HubModelDetails> = {}): HubModelDetails {
  return {
    id: 'owner/name',
    task: null,
    license: null,
    downloads: 0,
    likes: 0,
    updated: null,
    gated: false,
    parameters: null,
    bytes: 500_000_000,
    type: 'gpt2',
    weights: 'safetensors',
    quantized: false,
    revision: 'main',
    created: null,
    languages: [],
    baseModels: [],
    relation: null,
    datasets: [],
    papers: [],
    dtypes: [],
    files: [
      { name: 'model.safetensors', size: 500_000_000 },
      { name: 'tokenizer.json', size: 1 },
    ],
    download: null,
    config: GPT2,
    locked: null,
    ...changes,
  };
}

const abilities = (changes: Partial<HubModelDetails> = {}, memory: number | null = 16e9) => {
  const model = details(changes);
  return Object.fromEntries(
    modelAbilities(model, readSpec(model.config), memory).map(({ label, ability }) => [
      label,
      ability,
    ]),
  );
};

describe('modelAbilities', () => {
  it('has every view of an architecture TrainLoss knows', () => {
    expect(abilities()).toEqual({
      Architecture: 'yes',
      Weights: 'yes',
      Tokenizer: 'yes',
      Pass: 'yes',
    });
  });

  it('runs PyTorch weights, but cannot look into them', () => {
    expect(abilities({ weights: 'pytorch' })).toMatchObject({ Weights: 'no', Pass: 'yes' });
  });

  it('needs a tokenizer and enough memory for a pass', () => {
    expect(abilities({ files: [{ name: 'model.safetensors', size: 1 }] })).toMatchObject({
      Tokenizer: 'no',
      Pass: 'no',
    });
    expect(abilities({ bytes: 40e9 })).toMatchObject({ Weights: 'yes', Pass: 'no' });
    expect(abilities({ bytes: 40e9 }, null)).toMatchObject({ Pass: 'yes' });
  });

  it('does not promise what it has not checked', () => {
    const config = { ...GPT2, model_type: 'gpt_new' };
    expect(abilities({ type: 'gpt_new', config })).toEqual({
      Architecture: 'maybe',
      Weights: 'maybe',
      Tokenizer: 'yes',
      Pass: 'maybe',
    });
    expect(abilities({ quantized: true })).toMatchObject({ Weights: 'no', Pass: 'no' });
  });

  it('has only the drawing of a model with nothing but tensors to go by', () => {
    const config = { model_type: 'canary' };
    expect(abilities({ type: 'canary', config })).toEqual({
      Architecture: 'yes',
      'Other views': 'no',
    });
    expect(abilities({ type: null, config: null, weights: null })).toEqual({
      Architecture: 'no',
      'Other views': 'no',
    });
  });
});
