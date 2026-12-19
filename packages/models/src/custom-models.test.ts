import { describe, expect, it } from 'vitest';
import {
  checkCustomModel,
  customIdOf,
  customModelGuide,
  customParameters,
  customSource,
  TRANSFORMER_FAMILIES,
} from './custom-models';
import { LANDMARK_MODELS } from './landmarks';
import { analyzeNetwork } from './network';
import { NETWORK_LANDMARKS } from './network-landmarks';
import { countParameters } from './params';
import { PAPERS, paperPdf } from './papers';
import { isRecognizedModelType, specFromConfig } from './spec';

const NOW = new Date('2026-12-19T12:00:00Z');

function pythia() {
  return {
    id: 'pythia-70m-copy',
    name: 'Pythia-70M',
    organization: 'EleutherAI',
    released: 2023,
    summary: 'The smallest model of the Pythia suite, trained on the Pile in one fixed order.',
    trainingData: 'The Pile',
    trainingTokens: 300e9,
    license: 'Apache-2.0',
    repository: 'EleutherAI/pythia-70m',
    architecture: {
      kind: 'transformer',
      config: {
        model_type: 'gpt_neox',
        vocab_size: 50304,
        hidden_size: 512,
        num_hidden_layers: 6,
        num_attention_heads: 8,
        intermediate_size: 2048,
        max_position_embeddings: 2048,
        rotary_pct: 0.25,
        use_parallel_residual: true,
      },
    },
    papers: {
      introduced: ['biderman-2023'],
      foundations: [
        'vaswani-2017',
        {
          id: 'smith-2026',
          title: 'A Paper the User Has',
          authors: 'A. Smith',
          year: 2026,
          venue: 'arXiv',
          identifier: null,
          contribution: 'Something the model builds on.',
          file: 'papers/smith.pdf',
        },
      ],
    },
  };
}

describe('model entries', () => {
  it('accepts a transformer entry and fills in the built-in papers', () => {
    const checked = checkCustomModel(pythia(), NOW);
    expect(checked.ok).toBe(true);
    if (!checked.ok) return;
    expect(checked.model.papers.introduced[0]!.title).toMatch(/^Pythia/);
    expect(checked.model.papers.foundations.map((paper) => paper.id)).toEqual([
      'vaswani-2017',
      'smith-2026',
    ]);
    expect(checked.files).toEqual({ 'smith-2026': 'papers/smith.pdf' });
    expect(checked.model.kept).toEqual(['smith-2026']);
    expect(checked.model.repository).toBe('EleutherAI/pythia-70m');
    // The file is kept with the entry, not stored in it.
    expect(JSON.stringify(checked.model)).not.toContain('smith.pdf');
    expect(checked.model.createdAt).toBe(NOW.toISOString());
    const config = pythia().architecture.config;
    expect(customParameters(checked.model)).toBe(countParameters(specFromConfig(config)).total);
  });

  it('accepts every built-in network as a network entry', () => {
    for (const landmark of NETWORK_LANDMARKS) {
      const checked = checkCustomModel(
        {
          id: `copy-${landmark.id}`,
          name: landmark.name,
          organization: landmark.organization,
          released: landmark.released,
          summary: 'A copy.',
          trainingData: landmark.trainingData,
          trainingTokens: null,
          license: null,
          repository: null,
          architecture: {
            kind: 'network',
            input: landmark.input,
            output: landmark.output,
            network: landmark.network,
          },
          papers: { introduced: ['lecun-1998'] },
        },
        NOW,
      );
      expect(checked.ok ? [] : checked.problems, landmark.id).toEqual([]);
      if (checked.ok) {
        expect(customParameters(checked.model)).toBe(analyzeNetwork(landmark.network).total);
      }
    }
  });

  it('accepts every built-in transformer configuration', () => {
    for (const landmark of LANDMARK_MODELS) {
      const entry = { ...pythia(), architecture: { kind: 'transformer', config: landmark.config } };
      const checked = checkCustomModel(entry, NOW);
      expect(checked.ok ? [] : checked.problems, landmark.name).toEqual([]);
    }
  });

  it('names each problem by the field it is in', () => {
    const entry = pythia() as Record<string, unknown>;
    entry['id'] = 'Not An Id';
    entry['relased'] = 2023;
    const architecture = entry['architecture'] as { config: Record<string, unknown> };
    architecture.config['num_attention_heads'] = 7;
    const papers = entry['papers'] as { introduced: unknown[] };
    papers.introduced = ['no-such-paper'];
    const checked = checkCustomModel(entry, NOW);
    expect(checked.ok).toBe(false);
    if (checked.ok) return;
    expect(checked.problems).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/^id: /),
        'relased: is not a field of this format',
        expect.stringMatching(/^architecture\.config: The width \(512\) must divide evenly/),
        'papers.introduced[0]: no built-in paper is called no-such-paper',
      ]),
    );
  });

  it('takes a repository only for transformers, in owner/name form', () => {
    const bad = { ...pythia(), repository: 'not a repo' };
    const checked = checkCustomModel(bad, NOW);
    expect(checked.ok ? [] : checked.problems).toEqual([
      'repository: must be a Hugging Face repository such as EleutherAI/pythia-70m',
    ]);
  });

  it('rejects families TrainLoss cannot draw and networks whose shapes do not fit', () => {
    const unknown = pythia();
    unknown.architecture.config.model_type = 'mamba';
    const checked = checkCustomModel(unknown, NOW);
    expect(checked.ok).toBe(false);
    if (!checked.ok) expect(checked.problems[0]).toMatch(/^architecture\.config\.model_type: /);

    const network = checkCustomModel(
      {
        ...pythia(),
        architecture: {
          kind: 'network',
          input: 'a 4 × 4 image',
          output: 'one value',
          network: {
            layers: [
              { kind: 'input', name: 'Image', shape: [1, 4, 4], description: 'tiny' },
              { kind: 'conv', name: 'C1', filters: 2, kernel: 9 },
              { kind: 'dense', name: 'Out', units: 1, activaton: 'relu' },
            ],
          },
        },
      },
      NOW,
    );
    expect(network.ok).toBe(false);
    if (!network.ok) {
      expect(network.problems).toEqual([
        'architecture.network.layers[2].activaton: is not a field of this format',
      ]);
    }
  });

  it('lists the same families the configuration reader knows', () => {
    for (const family of TRANSFORMER_FAMILIES) expect(isRecognizedModelType(family)).toBe(true);
    expect(isRecognizedModelType('mamba')).toBe(false);
  });

  it('writes a guide with every family, every layer kind and the built-in papers', () => {
    const guide = customModelGuide();
    for (const family of TRANSFORMER_FAMILIES) expect(guide).toContain(`- ${family}:`);
    for (const kind of ['input', 'dense', 'conv', 'pool', 'embedding', 'recurrent', 'residual']) {
      expect(guide).toContain(`- ${kind}:`);
    }
    expect(guide).toContain('- vaswani-2017: Attention Is All You Need (2017)');
    expect(guide).toContain('Example, LeNet-5:');
  });

  it('names custom sources', () => {
    expect(customSource('mamba-130m')).toBe('custom:mamba-130m');
    expect(customIdOf('custom:mamba-130m')).toBe('mamba-130m');
    expect(customIdOf('hf:openai-community/gpt2')).toBeNull();
  });
});

describe('open copies of papers', () => {
  it('reads arXiv papers from arXiv and others from their listed copy', () => {
    expect(paperPdf(PAPERS.get('vaswani-2017')!)).toBe('https://arxiv.org/pdf/1706.03762');
    expect(paperPdf(PAPERS.get('lecun-1998')!)).toMatch(/lecun-98\.pdf$/);
    expect(paperPdf(PAPERS.get('hebb-1949')!)).toBeNull();
    expect(paperPdf({ identifier: 'arXiv:2501.00656v2' })).toBe(
      'https://arxiv.org/pdf/2501.00656v2',
    );
    expect(paperPdf({ identifier: 'doi:10.1038/323533a0' })).toBeNull();
  });

  it('gives every listed copy as a web address', () => {
    for (const paper of PAPERS.values()) {
      if (paper.pdf) expect(paper.pdf, paper.id).toMatch(/^https?:\/\/\S+\.pdf$/);
    }
  });
});
