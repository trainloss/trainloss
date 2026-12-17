import { DOCUMENTED_DATASETS, formatDatasetSize } from '@trainloss/models';
import { FileText, FolderOpen, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { invoke } from '../../lib/bridge';
import { basename, relativeTo } from '../../lib/paths';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import { IconButton } from '../../ui/IconButton';
import { Item, Section, SideView } from '../../ui/SideList';
import { catalogSource } from '../dataset/composition';

function openDataset(source: string) {
  useEditors.getState().open({ kind: 'dataset', source });
}

export function DatasetsView() {
  const workspace = useWorkspace((state) => state.workspace);
  const [found, setFound] = useState<string[]>([]);
  const [recent, setRecent] = useState<string[]>([]);

  const refresh = useCallback(() => {
    invoke('datasets:scan').then(setFound).catch(notifyError);
    invoke('datasets:recent').then(setRecent).catch(notifyError);
  }, []);

  useEffect(refresh, [refresh, workspace]);

  const choose = async (kind: 'file' | 'folder') => {
    try {
      const path = await invoke('datasets:open', kind);
      if (path) {
        openDataset(path);
        refresh();
      }
    } catch (error) {
      notifyError(error);
    }
  };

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
          <IconButton label="Refresh" size="sm" onClick={refresh}>
            <RefreshCw size={13} strokeWidth={1.8} />
          </IconButton>
        </>
      }
    >
      {workspace && found.length ? (
        <Section title="In this folder">
          {found.map((path) => (
            <Item
              key={path}
              name={relativeTo(workspace.root, path) || basename(path)}
              title={path}
              onOpen={() => openDataset(path)}
            />
          ))}
        </Section>
      ) : null}

      {recent.length ? (
        <Section title="Recent">
          {recent.map((path) => (
            <Item key={path} name={basename(path)} title={path} onOpen={() => openDataset(path)} />
          ))}
        </Section>
      ) : null}

      <Section title="Catalog">
        {DOCUMENTED_DATASETS.map((dataset) => (
          <Item
            key={dataset.id}
            name={dataset.name}
            detail={`${formatDatasetSize(dataset.total, dataset.unit)} · ${dataset.year}`}
            title={dataset.id}
            onOpen={() => openDataset(catalogSource(dataset.id))}
          />
        ))}
      </Section>
    </SideView>
  );
}
