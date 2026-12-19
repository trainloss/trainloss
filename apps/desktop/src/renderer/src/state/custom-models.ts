import {
  customIdOf,
  networkLandmarkFor,
  PAPERS,
  papersFor,
  type CustomModel,
  type ModelPapers,
} from '@trainloss/models';
import { create } from 'zustand';
import { parseModelSource } from '@shared/models';
import type { PaperRef } from '@shared/papers';
import { invoke, subscribe } from '../lib/bridge';
import { notifyError } from './notifications';

/** The model entries made from papers, which the main process keeps. */
export const useCustomModels = create<{ models: CustomModel[]; loaded: boolean }>()(() => ({
  models: [],
  loaded: false,
}));

let syncing = false;

/** Follows the entries: once at start, then each time one is saved or deleted. */
export function syncCustomModels(): void {
  if (syncing) return;
  syncing = true;
  subscribe('models:customChanged', (models) => useCustomModels.setState({ models, loaded: true }));
  invoke('models:custom')
    .then((models) => useCustomModels.setState({ models, loaded: true }))
    .catch(notifyError);
}

export function customModelFor(source: string): CustomModel | undefined {
  const id = customIdOf(source);
  return id === null
    ? undefined
    : useCustomModels.getState().models.find((model) => model.id === id);
}

/** The papers behind the model a source names, introduced first, or null when unknown. */
export function papersOfSource(
  source: string,
): { papers: ModelPapers; owner: string | null } | null {
  const custom = customModelFor(source);
  if (custom) return { papers: custom.papers, owner: custom.id };
  const network = networkLandmarkFor(source);
  if (network) {
    const papers = papersFor(network.id);
    return papers ? { papers, owner: null } : null;
  }
  try {
    const parsed = parseModelSource(source);
    if (parsed.kind !== 'hub') return null;
    const papers = papersFor(parsed.repo);
    return papers ? { papers, owner: null } : null;
  } catch {
    return null;
  }
}

/** The reference for one of a model's papers: built in, or kept with a model entry. */
export function paperRef(id: string, owner: string | null): PaperRef {
  return owner && !PAPERS.has(id) ? { kind: 'custom', model: owner, id } : { kind: 'builtin', id };
}
