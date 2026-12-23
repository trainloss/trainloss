import { describe, expect, it } from 'vitest';
import {
  EXACT_MATCH,
  filesWithin,
  arxivId,
  hubTarget,
  isRepositoryId,
  licenseName,
  matchScore,
  modelFit,
  readSearch,
  rowCategoryName,
  taskName,
} from './hub';

describe('hubTarget', () => {
  it('reads addresses of models, datasets and papers', () => {
    const model = { kind: 'models', id: 'HuggingFaceTB/SmolLM2-135M' };
    for (const address of [
      'https://huggingface.co/HuggingFaceTB/SmolLM2-135M',
      'huggingface.co/HuggingFaceTB/SmolLM2-135M/',
      'https://www.huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/main?x=1#y',
      'hf.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json',
    ]) {
      expect(hubTarget(address), address).toEqual(model);
    }
    expect(hubTarget('https://huggingface.co/datasets/roneneldan/TinyStories/viewer')).toEqual({
      kind: 'datasets',
      id: 'roneneldan/TinyStories',
    });
    expect(hubTarget('https://huggingface.co/datasets/squad/tree/main')).toEqual({
      kind: 'datasets',
      id: 'squad',
    });
    const paper = { kind: 'papers', id: '2305.07759' };
    expect(hubTarget('https://huggingface.co/papers/2305.07759')).toEqual(paper);
    expect(hubTarget('https://arxiv.org/abs/2305.07759v2')).toEqual(paper);
    expect(hubTarget('arxiv.org/pdf/2305.07759.pdf')).toEqual(paper);
  });

  it('leaves other pages and other sites alone', () => {
    for (const address of [
      'https://huggingface.co/',
      'https://huggingface.co/docs/transformers/index',
      'https://huggingface.co/spaces/a/b',
      'https://huggingface.co/HuggingFaceTB',
      'https://github.com/trainloss/trainloss',
      'https://arxiv.org/list/cs.CL/recent',
      'https://huggingface.co.example/a/b',
      'not an address',
    ]) {
      expect(hubTarget(address), address).toBeNull();
    }
  });
});

describe('readSearch', () => {
  it('knows a name, an address and an arXiv number from words', () => {
    expect(readSearch('openai-community/gpt2', 'models')).toEqual({
      kind: 'models',
      id: 'openai-community/gpt2',
    });
    expect(readSearch(' hf:a/b ', 'datasets')).toEqual({ kind: 'datasets', id: 'a/b' });
    expect(readSearch('arXiv:2305.07759v1', 'models')).toEqual({
      kind: 'papers',
      id: '2305.07759',
    });
    expect(readSearch('https://huggingface.co/datasets/a/b', 'models')).toEqual({
      kind: 'datasets',
      id: 'a/b',
    });
    for (const words of ['', 'gpt2', 'tiny stories', 'a / b', 'input/output pairs']) {
      expect(readSearch(words, 'models'), words).toBeNull();
    }
    expect(readSearch('a/b', 'papers')).toBeNull();
  });
});

describe('names', () => {
  it('accepts what the Hub accepts as a repository', () => {
    for (const id of ['gpt2', 'a/b', 'HuggingFaceTB/SmolLM2-135M', 'x/y.z_1']) {
      expect(isRepositoryId(id), id).toBe(true);
    }
    for (const id of ['', 'a/b/c', '../a', 'a/..', 'a b', 'a/b?x', null, 7]) {
      expect(isRepositoryId(id), String(id)).toBe(false);
    }
    expect(arxivId('2305.07759v3')).toBe('2305.07759');
    expect(arxivId('v3')).toBeNull();
  });

  it('writes licenses, tasks and sizes the way people do', () => {
    expect(licenseName('apache-2.0')).toBe('Apache 2.0');
    expect(licenseName('cc-by-nc-sa-4.0')).toBe('CC BY-NC-SA 4.0');
    expect(licenseName('cc-by-sa-3.0')).toBe('CC BY-SA 3.0');
    expect(licenseName('llama3.2')).toBe('Llama 3.2');
    expect(licenseName('some-new-one')).toBe('some-new-one');
    expect(taskName('text-generation')).toBe('Text generation');
    expect(taskName('fill-mask')).toBe('Fill in the mask');
    expect(rowCategoryName('1M<n<10M')).toBe('1M to 10M');
  });
});

describe('matchScore', () => {
  it('finds words in any order, however the name is written', () => {
    expect(matchScore('tiny stories', 'roneneldan/TinyStories-33M')).toBeGreaterThan(0);
    expect(matchScore('135m smol', 'HuggingFaceTB/SmolLM2-135M')).toBeGreaterThan(0);
    expect(matchScore('gpt-2', 'GPT-2')).toBeGreaterThan(matchScore('gpt-2', 'GPT-2 Medium'));
    expect(matchScore('smol llama', 'HuggingFaceTB/SmolLM2-135M', 'llama')).toBeGreaterThan(0);
    expect(matchScore('mamba', 'HuggingFaceTB/SmolLM2-135M', 'llama')).toBe(0);
    expect(matchScore('', 'anything')).toBeGreaterThan(0);
    expect(matchScore('  -- ', 'anything')).toBeGreaterThan(0);
  });

  it('takes the last part of a name as a name of its own', () => {
    expect(matchScore('gpt2', 'openai-community/gpt2')).toBeGreaterThanOrEqual(EXACT_MATCH);
    expect(matchScore('openai-community/gpt2', 'openai-community/gpt2')).toBeGreaterThanOrEqual(
      EXACT_MATCH,
    );
    expect(matchScore('tiny', 'owner/tiny-model')).toBe(matchScore('tiny', 'tiny-model'));
    expect(matchScore('owner tiny', 'owner/tiny-model')).toBeGreaterThan(0);
  });
});

describe('modelFit', () => {
  it('says what TrainLoss can do with a model', () => {
    const fit = (
      type: string | null,
      weights: 'safetensors' | 'pytorch' | null,
      quantized = false,
    ) => modelFit({ type, weights, quantized });
    expect(fit('llama', 'safetensors')).toBe('runs');
    expect(fit('gpt_neo', 'pytorch')).toBe('runs');
    expect(fit('llama', 'safetensors', true)).toBe('opens');
    expect(fit('t5', 'safetensors')).toBe('opens');
    expect(fit(null, 'safetensors')).toBe('opens');
    expect(fit(null, 'pytorch')).toBe('closed');
    expect(fit('llama', null)).toBe('closed');
  });
});

describe('filesWithin', () => {
  it('takes files from the first while they fit, and always one', () => {
    expect(filesWithin([5, 5, 5], 10)).toBe(2);
    expect(filesWithin([5, 5, 5], Infinity)).toBe(3);
    expect(filesWithin([50, 5], 10)).toBe(1);
    expect(filesWithin([], 10)).toBe(0);
  });
});
