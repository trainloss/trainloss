import { describe, expect, it } from 'vitest';
import { hubQuery } from '@shared/hub';
import { checkQuery, searchPath } from './query';

const params = (path: string) => new URL(path, 'https://huggingface.co').searchParams;

describe('searchPath', () => {
  it('asks for models by text, task, size and license', () => {
    const path = searchPath(
      hubQuery('models', {
        text: ' tiny stories ',
        task: 'text-generation',
        license: 'mit',
        parameters: [50_000_000, 350_000_000],
        sort: 'trending',
      }),
      null,
    );
    expect(path).toMatch(/^\/api\/models\?/);
    const asked = params(path);
    expect(asked.get('search')).toBe('tiny stories');
    expect(asked.get('pipeline_tag')).toBe('text-generation');
    expect(asked.get('filter')).toBe('license:mit');
    // The Hub reads "min:50M" as 50 parameters.
    expect(asked.get('num_parameters')).toBe('min:50000000,max:350000000');
    expect(asked.get('sort')).toBe('trendingScore');
    expect(asked.getAll('expand[]')).toContain('safetensors');
  });

  it('leaves out bounds and filters that are not set', () => {
    const asked = params(searchPath(hubQuery('models', { parameters: [null, 1000] }), 'next='));
    expect(asked.get('num_parameters')).toBe('max:1000');
    expect(asked.has('search')).toBe(false);
    expect(asked.has('filter')).toBe(false);
    expect(asked.get('cursor')).toBe('next=');
  });

  it('asks for datasets by their own filters', () => {
    const path = searchPath(
      hubQuery('datasets', {
        rows: '1M<n<10M',
        language: 'en',
        modality: 'text',
        task: 'text-generation',
        related: 'arxiv:2305.07759',
      }),
      null,
    );
    expect(path).toMatch(/^\/api\/datasets\?/);
    expect(params(path).get('filter')).toBe(
      'task_categories:text-generation,language:en,size_categories:1M<n<10M,modality:text,arxiv:2305.07759',
    );
  });

  it('searches papers, and lists the trending ones in numbered pages without a search', () => {
    expect(searchPath(hubQuery('papers', { text: 'small models' }), null)).toBe(
      '/api/papers/search?q=small+models&limit=60',
    );
    expect(searchPath(hubQuery('papers'), '2')).toBe(
      '/api/daily_papers?sort=trending&limit=30&p=2',
    );
  });
});

describe('checkQuery', () => {
  it('takes what the page sends and nothing else', () => {
    const query = hubQuery('datasets', { rows: '1M<n<10M', related: 'dataset:a/b-c_d.e' });
    expect(checkQuery(query)).toBe(query);
    for (const wrong of [
      null,
      {},
      { ...query, kind: 'spaces' },
      { ...query, sort: 'name' },
      { ...query, text: 'x'.repeat(301) },
      { ...query, license: 'mit&private=true' },
      { ...query, related: 'region:us' },
      { ...query, parameters: ['1', null] },
      { ...query, parameters: [1] },
    ]) {
      expect(() => checkQuery(wrong)).toThrow('Not a search');
    }
  });
});
