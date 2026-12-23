import { describe, expect, it } from 'vitest';
import { modelFit } from '@shared/hub';
import {
  parseDataset,
  parseModel,
  parseModelOrigins,
  parsePaper,
  parseRows,
  parseSubsets,
  plainDescription,
} from './parse';

/** Trimmed answers of the Hub, with the fields as it sends them. */
const SMOLLM = {
  id: 'HuggingFaceTB/SmolLM2-135M',
  pipeline_tag: 'text-generation',
  downloads: 1204511,
  likes: 171,
  gated: false,
  lastModified: '2025-02-06T21:03:04.000Z',
  config: { architectures: ['LlamaForCausalLM'], model_type: 'llama' },
  safetensors: { parameters: { BF16: 134515008 }, total: 134515008, totalFileSize: 269060552 },
  tags: ['transformers', 'safetensors', 'llama', 'en', 'license:apache-2.0', 'region:us'],
};

describe('parseModel', () => {
  it('reads what the list shows', () => {
    expect(parseModel(SMOLLM)).toEqual({
      id: 'HuggingFaceTB/SmolLM2-135M',
      task: 'text-generation',
      license: 'apache-2.0',
      downloads: 1204511,
      likes: 171,
      updated: '2025-02-06T21:03:04.000Z',
      gated: false,
      parameters: 134515008,
      bytes: 269060552,
      type: 'llama',
      weights: 'safetensors',
      quantized: false,
    });
    expect(parseModel({ tags: [] })).toBeNull();
    expect(parseModel(null)).toBeNull();
  });

  it('runs a model with PyTorch weights, as the first TinyStories models have', () => {
    const model = parseModel({
      id: 'roneneldan/TinyStories-33M',
      config: { model_type: 'gpt_neo' },
      tags: ['transformers', 'pytorch', 'gpt_neo', 'arxiv:2305.07759'],
    })!;
    expect(model.weights).toBe('pytorch');
    expect(modelFit(model)).toBe('runs');
  });

  it('closes copies in other formats, whatever tags they took over', () => {
    const gguf = parseModel({
      id: 'mradermacher/SmolLM2-135M-Instruct-GGUF',
      tags: ['transformers', 'gguf', 'safetensors', 'onnx', 'pytorch'],
    })!;
    expect(gguf.weights).toBeNull();
    expect(modelFit(gguf)).toBe('closed');
    // Real safetensors weights count, with a GGUF copy beside them or not.
    const both = parseModel({ ...SMOLLM, tags: [...SMOLLM.tags, 'gguf', 'onnx'] })!;
    expect(modelFit(both)).toBe('runs');
  });

  it('tells quantized weights by their tags and their data types', () => {
    const tagged = (tag: string) => parseModel({ ...SMOLLM, tags: [...SMOLLM.tags, tag] })!;
    for (const tag of ['4-bit', '8bit', 'gptq', 'awq', 'bitsandbytes', 'compressed-tensors']) {
      expect(tagged(tag).quantized, tag).toBe(true);
    }
    expect(modelFit(tagged('4-bit'))).toBe('opens');
    // The official Instruct model has this tag for its ONNX export.
    expect(tagged('base_model:quantized:HuggingFaceTB/SmolLM2-135M').quantized).toBe(false);
    const stored = (parameters: Record<string, number>) =>
      parseModel({ ...SMOLLM, safetensors: { parameters, total: 1 } })!.quantized;
    expect(stored({ U8: 900, F16: 100 })).toBe(true);
    // Position ids and masks are whole numbers in ordinary models.
    expect(stored({ F32: 124439808, I64: 1024 })).toBe(false);
  });

  it('draws architectures it does not know, from their tensors', () => {
    const model = parseModel({ ...SMOLLM, config: { model_type: 'gemma3_text' } })!;
    expect(modelFit(model)).toBe('opens');
  });

  it('names a license of its own', () => {
    const own = { license: 'other', license_name: 'deepseek' };
    expect(parseModel({ ...SMOLLM, cardData: own })?.license).toBe('deepseek');
    expect(parseModel({ ...SMOLLM, cardData: { license: ['mit', 'gpl-3.0'] } })?.license).toBe(
      'mit',
    );
  });

  it('reads the shorter entries listed with a paper', () => {
    const listed = { id: 'google/paligemma-3b-pt-224', gated: 'manual', numParameters: 2923466480 };
    expect(parseModel(listed)).toMatchObject({ parameters: 2923466480, gated: true, task: null });
  });
});

describe('parseModelOrigins', () => {
  it('finds the base model, how it was made, its data and papers', () => {
    expect(
      parseModelOrigins({
        cardData: { language: 'en', base_model: ['HuggingFaceTB/SmolLM2-135M'], datasets: ['a/b'] },
        tags: [
          'base_model:HuggingFaceTB/SmolLM2-135M',
          'base_model:finetune:HuggingFaceTB/SmolLM2-135M',
          'dataset:a/b',
          'dataset:c/d',
          'arxiv:2502.02737',
          'arxiv:2502.02737',
        ],
      }),
    ).toEqual({
      languages: ['en'],
      baseModels: ['HuggingFaceTB/SmolLM2-135M'],
      relation: 'finetune',
      datasets: ['a/b', 'c/d'],
      papers: ['2502.02737'],
    });
  });
});

describe('parseDataset', () => {
  it('reads what the list shows', () => {
    expect(
      parseDataset({
        id: 'roneneldan/TinyStories',
        gated: false,
        lastModified: '2024-08-12T13:27:26.000Z',
        likes: 1743,
        downloads: 410923,
        mainSize: 7621978240,
        tags: [
          'task_categories:text-generation',
          'language:en',
          'license:cdla-sharing-1.0',
          'size_categories:1M<n<10M',
          'format:parquet',
          'modality:text',
        ],
      }),
    ).toMatchObject({
      task: 'text-generation',
      license: 'cdla-sharing-1.0',
      rows: '1M<n<10M',
      bytes: 7621978240,
      formats: ['parquet'],
      modalities: ['text'],
      languages: ['en'],
    });
  });

  it('reads the shorter entries listed with a paper', () => {
    const rows = (numRows: number) =>
      parseDataset({
        id: 'a/b',
        datasetsServerInfo: { numRows, formats: ['json'], modalities: ['text'] },
      });
    expect(rows(2141709)).toMatchObject({ rows: '1M<n<10M', formats: ['json'] });
    expect(rows(999)?.rows).toBe('n<1K');
    expect(rows(1000)?.rows).toBe('1K<n<10K');
    expect(rows(5e12)?.rows).toBe('n>1T');
    expect(rows(0)?.rows).toBeNull();
  });
});

describe('parsePaper', () => {
  it('takes out the line breaks of the listing and keeps paragraphs', () => {
    const paper = {
      id: '2305.07759',
      title: 'TinyStories: How Small Can Language Models Be and Still Speak Coherent\n  English?',
      authors: [{ name: 'Ronen Eldan' }, { name: 'Yuanzhi Li' }],
      publishedAt: '2023-05-12T20:56:48.000Z',
      summary:
        'Language models are powerful, but\nthey often struggle.\n\nWe introduce TinyStories.',
      upvotes: 51,
    };
    const read = {
      id: '2305.07759',
      title: 'TinyStories: How Small Can Language Models Be and Still Speak Coherent English?',
      authors: ['Ronen Eldan', 'Yuanzhi Li'],
      published: '2023-05-12T20:56:48.000Z',
      summary:
        'Language models are powerful, but they often struggle.\n\nWe introduce TinyStories.',
      upvotes: 51,
    };
    expect(parsePaper(paper)).toEqual(read);
    // Lists put the paper one level down.
    expect(parsePaper({ paper, title: 'x' })).toEqual(read);
    expect(parsePaper({ id: 'not a number' })).toBeNull();
  });
});

describe('plainDescription', () => {
  const more =
    ' See the full description on the dataset page: https://huggingface.co/datasets/a/b.';

  it('leaves the sentences and drops the headings', () => {
    expect(
      plainDescription(
        `\n\n\t\n\t\t\n\t\tDataset Card\n\t\n\n\nShort   stories.\nFor small models.\n…${more}`,
      ),
    ).toBe('Short stories. For small models.');
    expect(plainDescription(undefined)).toBe('');
  });

  it('marks a sentence the Hub cut off', () => {
    expect(
      plainDescription(`Stories.\n\nIt also holds a,\nmore data that is a superset of…${more}`),
    ).toBe('Stories. It also holds a, more data that is a superset of…');
    const long =
      'A sentence that is long enough to be no heading, though it does not end where it was cut';
    expect(plainDescription(`${long}…${more}`)).toBe(`${long}…`);
  });

  it('keeps a description that is only a title', () => {
    expect(plainDescription('MNIST')).toBe('MNIST');
  });
});

describe('parseSubsets', () => {
  it('groups splits by subset, training data first', () => {
    const split = (config: string, name: string, rows: number) => ({
      config,
      split: name,
      num_rows: rows,
      num_bytes_parquet_files: rows * 10,
    });
    expect(
      parseSubsets({
        size: {
          splits: [split('en', 'test', 2), split('en', 'train', 9), split('fr', 'extra', 1)],
        },
      }),
    ).toEqual([
      {
        name: 'en',
        splits: [
          { name: 'train', rows: 9, bytes: 90 },
          { name: 'test', rows: 2, bytes: 20 },
        ],
      },
      { name: 'fr', splits: [{ name: 'extra', rows: 1, bytes: 10 }] },
    ]);
    expect(parseSubsets({})).toEqual([]);
  });
});

describe('parseRows', () => {
  it('reads columns of every kind and keeps cells in their order', () => {
    const value = (dtype: string) => ({ dtype, _type: 'Value' });
    const page = parseRows({
      features: [
        { name: 'image', type: { _type: 'Image' } },
        { name: 'label', type: { names: ['cat', 'dog'], _type: 'ClassLabel' } },
        { name: 'text', type: value('string') },
        { name: 'length', type: value('int64') },
        { name: 'ok', type: value('bool') },
        { name: 'made', type: value('timestamp[s]') },
        { name: 'answers', type: { text: { feature: value('string'), _type: 'List' } } },
        { name: 'tags', type: { feature: value('string'), _type: 'List' } },
        { name: 'sound', type: { sampling_rate: 16000, _type: 'Audio' } },
      ],
      rows: [
        {
          row_idx: 7,
          row: { text: 'Once', label: 1, image: { src: 'https://x/a.jpg', width: 28, height: 28 } },
          truncated_cells: ['text'],
        },
      ],
      num_rows_total: 60000,
    });
    expect(page.columns.map(({ kind }) => kind)).toEqual([
      'image',
      'label',
      'text',
      'number',
      'boolean',
      'text',
      'data',
      'data',
      'audio',
    ]);
    expect(page.columns[1]?.labels).toEqual(['cat', 'dog']);
    expect(page.rows[0]).toMatchObject({ index: 7, cut: [2] });
    expect(page.rows[0]?.cells.slice(1, 4)).toEqual([1, 'Once', null]);
    expect(page.total).toBe(60000);
    expect(parseRows({}).total).toBeNull();
  });
});
