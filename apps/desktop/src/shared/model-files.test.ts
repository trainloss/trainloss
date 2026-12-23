import { describe, expect, it } from 'vitest';
import { modelFiles, weightFiles, weightSize } from './model-files';

const list = (...names: string[]) => names.map((name) => ({ name, size: 10 }));
const names = (files: { name: string }[]) => files.map((file) => file.name);

describe('modelFiles', () => {
  it('takes one copy of the weights, with the configuration and tokenizer', () => {
    // The files of openai-community/gpt2, shortened.
    const gpt2 = list(
      '.gitattributes',
      '64.tflite',
      'README.md',
      'config.json',
      'flax_model.msgpack',
      'generation_config.json',
      'merges.txt',
      'model.safetensors',
      'onnx/config.json',
      'onnx/decoder_model.onnx',
      'pytorch_model.bin',
      'rust_model.ot',
      'tf_model.h5',
      'tokenizer.json',
      'tokenizer_config.json',
      'vocab.json',
    );
    expect(names(modelFiles(gpt2))).toEqual([
      'README.md',
      'config.json',
      'generation_config.json',
      'merges.txt',
      'model.safetensors',
      'tokenizer.json',
      'tokenizer_config.json',
      'vocab.json',
    ]);
  });

  it('takes numbered parts with their index, and not a second copy beside them', () => {
    const mistral = list(
      'config.json',
      'consolidated.safetensors',
      'model-00001-of-00002.safetensors',
      'model-00002-of-00002.safetensors',
      'model.safetensors.index.json',
      'pytorch_model-00001-of-00002.bin',
      'pytorch_model.bin.index.json',
      'tokenizer.model',
    );
    expect(names(modelFiles(mistral))).toEqual([
      'config.json',
      'model-00001-of-00002.safetensors',
      'model-00002-of-00002.safetensors',
      'model.safetensors.index.json',
      'tokenizer.model',
    ]);
    expect(weightSize(mistral)).toBe(30);
  });

  it('takes PyTorch weights when there are no others', () => {
    const files = list('config.json', 'pytorch_model.bin', 'training_args.bin', 'vocab.json');
    expect(names(modelFiles(files))).toEqual(['config.json', 'pytorch_model.bin', 'vocab.json']);
    expect(weightFiles(files)?.kind).toBe('pytorch');
  });

  it('takes nothing of a repository TrainLoss could not use', () => {
    // A diffusion pipeline keeps its models in folders and has no config.json of its own.
    expect(modelFiles(list('model_index.json', 'sd_xl.safetensors', 'unet/config.json'))).toEqual(
      [],
    );
    expect(modelFiles(list('config.json', 'model-Q4_K_M.gguf'))).toEqual([]);
    expect(weightSize(list('README.md'))).toBe(0);
  });
});
