import {
  analyzeNetwork,
  countParameters,
  customParameters,
  customSource,
  formatParameters,
  LANDMARK_MODELS,
  NETWORK_LANDMARKS,
  networkSource,
  papersFor,
  specFromConfig,
  type CustomModel,
} from '@trainloss/models';
import { FolderOpen, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';
import { matchScore, type LocalModel } from '@shared/hub';
import { hubSource, REPO_PATTERN } from '@shared/models';
import { invoke } from '../../lib/bridge';
import { formatBytes } from '../../lib/format';
import { useCustomModels } from '../../state/custom-models';
import { editorId, useEditors } from '../../state/editors';
import { followLibrary, refreshLibrary, useLibrary } from '../../state/library';
import { notify, notifyError } from '../../state/notifications';
import { IconButton } from '../../ui/IconButton';
import { Item, List, Section, SideView } from '../../ui/SideList';
import { SideSearch } from '../../ui/SideSearch';
import { removeFromDisk } from '../search/links';
import { openSearch } from '../search/store';

/** Landmark models in order of release, from the perceptron on. */
const LANDMARKS = [
  ...NETWORK_LANDMARKS.map((model) => ({
    key: model.id,
    name: model.name,
    released: model.released,
    title: papersFor(model.id)?.introduced[0]?.title ?? model.organization,
    source: networkSource(model.id),
    size: formatParameters(analyzeNetwork(model.network).total),
  })),
  ...LANDMARK_MODELS.map((model) => ({
    key: model.id,
    name: model.name,
    released: model.released,
    title: model.id,
    source: hubSource(model.id),
    size: formatParameters(countParameters(specFromConfig(model.config)).total),
  })),
].sort((a, b) => a.released - b.released);

function openModel(source: string) {
  useEditors.getState().open({ kind: 'model', source });
}

/** Right-clicking an entry made from a paper offers to delete it. */
async function entryMenu(model: CustomModel) {
  const picked = await invoke('menu:context', [
    { id: 'open', label: 'Open' },
    { id: 'delete', label: 'Delete…' },
  ]).catch(notifyError);
  if (picked === 'open') openModel(customSource(model.id));
  if (picked !== 'delete') return;
  const answer = await invoke('dialog:message', {
    message: `Delete “${model.name}”?`,
    detail: 'The entry and the paper copies kept for it are removed from TrainLoss.',
    buttons: ['Delete', 'Cancel'],
    defaultId: 1,
    cancelId: 1,
  }).catch(notifyError);
  if (answer !== 0) return;
  try {
    await invoke('models:customDelete', model.id);
    const editors = useEditors.getState();
    editors.close(editorId({ kind: 'model', source: customSource(model.id) }));
    notify(`Deleted ${model.name}`);
  } catch (error) {
    notifyError(error);
  }
}

/** Right-clicking a downloaded model offers to show or remove its files. */
async function downloadMenu(model: LocalModel) {
  const picked = await invoke('menu:context', [
    { id: 'open', label: 'Open' },
    { id: 'details', label: 'Show in Search' },
    { id: 'reveal', label: 'Show in folder' },
    { id: 'remove', label: 'Remove from this computer…' },
  ]).catch(notifyError);
  if (picked === 'open') openModel(model.source);
  if (picked === 'details') openSearch({ kind: 'models', id: model.name });
  if (picked === 'reveal') await invoke('shell:reveal', model.path).catch(notifyError);
  if (picked === 'remove') await removeFromDisk('model', model.name, model.name, model.bytes);
}

const sizeOf = (model: LocalModel) =>
  model.parameters ? formatParameters(model.parameters) : formatBytes(model.bytes);

export function ModelsView() {
  const models = useLibrary((state) => state.models);
  const customs = useCustomModels((state) => state.models);
  const [text, setText] = useState('');
  useEffect(followLibrary, []);

  const openFolder = async () => {
    try {
      const folder = await invoke('models:open');
      if (folder) {
        openModel(folder);
        await refreshLibrary();
      }
    } catch (error) {
      notifyError(error);
    }
  };

  const words = text.trim();
  const repository = REPO_PATTERN.test(words) ? words : null;
  const local = (place: LocalModel['place']) =>
    models.filter(
      (model) => model.place === place && matchScore(words, model.name, model.type ?? '') > 0,
    );
  const mine = customs.filter((model) => matchScore(words, model.name, model.organization) > 0);
  const landmarks = LANDMARKS.filter(
    (model) => matchScore(words, model.name, `${model.key} ${model.title}`) > 0,
  );

  return (
    <SideView
      actions={
        <>
          <IconButton label="Open model folder" size="sm" onClick={() => void openFolder()}>
            <FolderOpen size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Refresh" size="sm" onClick={() => void refreshLibrary()}>
            <RefreshCw size={13} strokeWidth={1.8} />
          </IconButton>
        </>
      }
    >
      <SideSearch
        label="Search models"
        value={text}
        onChange={setText}
        onSubmit={() =>
          repository
            ? openModel(hubSource(repository))
            : openSearch({ kind: 'models', text: words })
        }
      />
      {words ? (
        <List>
          {repository ? (
            <Item name={`Open ${repository}`} onOpen={() => openModel(hubSource(repository))} />
          ) : null}
          <Item
            name={`Search Hugging Face for “${words}”`}
            onOpen={() => openSearch({ kind: 'models', text: words })}
          />
        </List>
      ) : null}

      {(
        [
          ['In this folder', local('project')],
          ['Downloaded', local('cache')],
          ['Recent', local('recent')],
        ] as const
      ).map(([title, found]) =>
        found.length ? (
          <Section key={title} title={title}>
            {found.map((model) => (
              <Item
                key={model.path}
                name={model.name}
                detail={sizeOf(model)}
                title={model.path}
                onOpen={() => openModel(model.source)}
                {...(model.place === 'cache'
                  ? { onContextMenu: () => void downloadMenu(model) }
                  : {})}
              />
            ))}
          </Section>
        ) : null,
      )}

      {mine.length ? (
        <Section title="Your models">
          {mine.map((model) => (
            <Item
              key={model.id}
              name={model.name}
              detail={`${formatParameters(customParameters(model))} · ${model.released}`}
              title={model.summary}
              onOpen={() => openModel(customSource(model.id))}
              onContextMenu={() => void entryMenu(model)}
            />
          ))}
        </Section>
      ) : null}

      {landmarks.length ? (
        <Section title="Landmarks">
          {landmarks.map((model) => (
            <Item
              key={model.key}
              name={model.name}
              detail={`${model.size} · ${model.released}`}
              title={model.title}
              onOpen={() => openModel(model.source)}
            />
          ))}
        </Section>
      ) : null}
    </SideView>
  );
}
