import { DOCUMENTED_DATASETS, formatDatasetSize } from '@trainloss/models';
import { FileText, FolderOpen, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';
import { matchScore, type LocalDataset } from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { formatBytes } from '../../lib/format';
import { useEditors } from '../../state/editors';
import { followLibrary, refreshLibrary, useLibrary } from '../../state/library';
import { notifyError } from '../../state/notifications';
import { IconButton } from '../../ui/IconButton';
import { Item, List, Section, SideView } from '../../ui/SideList';
import { SideSearch } from '../../ui/SideSearch';
import { catalogSource } from '../dataset/composition';
import { removeFromDisk } from '../search/links';
import { openSearch } from '../search/store';

function openDataset(source: string) {
  useEditors.getState().open({ kind: 'dataset', source });
}

/** Right-clicking a downloaded dataset offers to show or remove its files. */
async function downloadMenu(dataset: LocalDataset, repository: string) {
  const picked = await invoke('menu:context', [
    { id: 'open', label: 'Open' },
    { id: 'details', label: 'Show in Search' },
    { id: 'reveal', label: 'Show in folder' },
    { id: 'remove', label: 'Remove from this computer…' },
  ]).catch(notifyError);
  if (picked === 'open') openDataset(dataset.path);
  if (picked === 'details') openSearch({ kind: 'datasets', id: repository });
  if (picked === 'reveal') await invoke('shell:reveal', dataset.path).catch(notifyError);
  if (picked === 'remove') {
    await removeFromDisk('dataset', dataset.path, dataset.name, dataset.bytes);
  }
}

export function DatasetsView() {
  const datasets = useLibrary((state) => state.datasets);
  const [text, setText] = useState('');
  useEffect(followLibrary, []);

  const choose = async (kind: 'file' | 'folder') => {
    try {
      const path = await invoke('datasets:open', kind);
      if (path) {
        openDataset(path);
        await refreshLibrary();
      }
    } catch (error) {
      notifyError(error);
    }
  };

  const words = text.trim();
  const local = (place: LocalDataset['place']) =>
    datasets.filter(
      (dataset) =>
        dataset.place === place && matchScore(words, dataset.name, dataset.repository ?? '') > 0,
    );
  const documented = DOCUMENTED_DATASETS.filter(
    (dataset) => matchScore(words, dataset.name, dataset.id) > 0,
  );
  const search = () => openSearch({ kind: 'datasets', text: words });

  return (
    <SideView
      actions={
        <>
          <IconButton label="Open dataset file" size="sm" onClick={() => void choose('file')}>
            <FileText size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Open dataset folder" size="sm" onClick={() => void choose('folder')}>
            <FolderOpen size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Refresh" size="sm" onClick={() => void refreshLibrary()}>
            <RefreshCw size={13} strokeWidth={1.8} />
          </IconButton>
        </>
      }
    >
      <SideSearch label="Search datasets" value={text} onChange={setText} onSubmit={search} />
      {words ? (
        <List>
          <Item name={`Search Hugging Face for “${words}”`} onOpen={search} />
        </List>
      ) : null}

      {(
        [
          ['In this folder', local('project')],
          ['Downloaded', local('downloaded')],
          ['Recent', local('recent')],
        ] as const
      ).map(([title, found]) =>
        found.length ? (
          <Section key={title} title={title}>
            {found.map((dataset) => (
              <Item
                key={dataset.path}
                name={dataset.name}
                detail={formatBytes(dataset.bytes)}
                title={dataset.path}
                onOpen={() => openDataset(dataset.path)}
                {...(dataset.repository
                  ? { onContextMenu: () => void downloadMenu(dataset, dataset.repository!) }
                  : {})}
              />
            ))}
          </Section>
        ) : null,
      )}

      {documented.length ? (
        <Section title="Catalog">
          {documented.map((dataset) => (
            <Item
              key={dataset.id}
              name={dataset.name}
              detail={`${formatDatasetSize(dataset.total, dataset.unit)} · ${dataset.year}`}
              title={dataset.id}
              onOpen={() => openDataset(catalogSource(dataset.id))}
            />
          ))}
        </Section>
      ) : null}
    </SideView>
  );
}
