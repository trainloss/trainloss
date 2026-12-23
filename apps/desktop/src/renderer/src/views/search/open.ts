import { modelFit } from '@shared/hub';
import { hubSource } from '@shared/models';
import { arxivPaper } from '@shared/papers';
import { useCustomModels } from '../../state/custom-models';
import { useEditors } from '../../state/editors';
import { useLibrary } from '../../state/library';
import { referencePdf } from '../agent/store';
import { openPaper } from '../model/PapersView';
import { ownEntries, type OwnEntry } from './own';
import { choose, listed, useSearch, type Detail } from './store';

/** The entry on this computer that a result or a link stands for. */
export function ownEntry({ kind, id }: Detail): OwnEntry | null {
  const { models, datasets } = useLibrary.getState();
  const customs = useCustomModels.getState().models;
  return ownEntries(kind, { models, datasets, customs }).find((entry) => entry.id === id) ?? null;
}

/** Opens a model on the Hub, which reads its downloaded copy when there is one. */
export function openHubModel(id: string): void {
  useEditors.getState().open({ kind: 'model', source: hubSource(id) });
}

export function openArxivPaper(id: string, title: string): void {
  openPaper(arxivPaper(id), title);
}

/** Attaches a paper to the next message for the agent. */
export function askAboutPaper(id: string, title: string): void {
  referencePdf({ kind: 'paper', ref: arxivPaper(id) }, title);
}

/** Asks which part of a dataset to download. */
export function askForDataset(id: string): void {
  useSearch.setState({ asking: id });
}

/**
 * Does with a result what its main button does: opens a model, a paper or a dataset that is
 * here, and offers to download a dataset that is not.
 */
export function openResult(detail: Detail): void {
  if (detail.from === 'own') {
    const entry = ownEntry(detail);
    if (entry) useEditors.getState().open(entry.open);
    return;
  }
  const { lists } = useSearch.getState();
  switch (detail.kind) {
    case 'models': {
      const model = listed(lists.models, detail.id);
      if (model && modelFit(model) === 'closed') choose(detail);
      else openHubModel(detail.id);
      return;
    }
    case 'datasets': {
      const here = useLibrary
        .getState()
        .datasets.find(({ repository }) => repository === detail.id);
      choose(detail);
      if (here) useEditors.getState().open({ kind: 'dataset', source: here.path });
      else askForDataset(detail.id);
      return;
    }
    case 'papers':
      openArxivPaper(detail.id, listed(lists.papers, detail.id)?.title ?? `arXiv ${detail.id}`);
  }
}
