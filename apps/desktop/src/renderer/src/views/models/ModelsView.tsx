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
import { useCallback, useEffect, useId, useState } from 'react';
import { hubSource, REPO_PATTERN } from '@shared/models';
import { invoke } from '../../lib/bridge';
import { basename, relativeTo } from '../../lib/paths';
import { useCustomModels } from '../../state/custom-models';
import { editorId, useEditors } from '../../state/editors';
import { notify, notifyError } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { Item, Section, SideView } from '../../ui/SideList';
import styles from './ModelsView.module.css';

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

interface Scan {
  workspace: string[];
  cache: { repo: string; path: string }[];
}

function HubForm() {
  const id = useId();
  const [repo, setRepo] = useState('');
  const valid = REPO_PATTERN.test(repo.trim());
  const submit = () => {
    if (valid) openModel(hubSource(repo.trim()));
  };
  return (
    <form
      className={styles.hub}
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label htmlFor={id} className={styles.label}>
        Hugging Face repository
      </label>
      <div className={styles.inline}>
        <input
          id={id}
          className={styles.input}
          spellCheck={false}
          value={repo}
          onChange={(event) => setRepo(event.target.value)}
        />
        <Button type="submit" disabled={!valid}>
          Open
        </Button>
      </div>
    </form>
  );
}

export function ModelsView() {
  const workspace = useWorkspace((state) => state.workspace);
  const [scan, setScan] = useState<Scan | null>(null);
  const [recent, setRecent] = useState<string[]>([]);
  const customs = useCustomModels((state) => state.models);

  const refresh = useCallback(() => {
    invoke('models:scan').then(setScan).catch(notifyError);
    invoke('models:recent').then(setRecent).catch(notifyError);
  }, []);

  useEffect(refresh, [refresh, workspace]);

  const openFolder = async () => {
    try {
      const folder = await invoke('models:open');
      if (folder) {
        openModel(folder);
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
          <IconButton label="Open model folder" size="sm" onClick={() => void openFolder()}>
            <FolderOpen size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Refresh" size="sm" onClick={refresh}>
            <RefreshCw size={13} strokeWidth={1.8} />
          </IconButton>
        </>
      }
    >
      <HubForm />

      {workspace && scan?.workspace.length ? (
        <Section title="In this folder">
          {scan.workspace.map((path) => (
            <Item
              key={path}
              name={relativeTo(workspace.root, path) || basename(path)}
              title={path}
              onOpen={() => openModel(path)}
            />
          ))}
        </Section>
      ) : null}

      {recent.length ? (
        <Section title="Recent">
          {recent.map((path) => (
            <Item key={path} name={basename(path)} title={path} onOpen={() => openModel(path)} />
          ))}
        </Section>
      ) : null}

      {scan?.cache.length ? (
        <Section title="Hugging Face cache">
          {scan.cache.map(({ repo, path }) => (
            <Item key={path} name={repo} title={path} onOpen={() => openModel(path)} />
          ))}
        </Section>
      ) : null}

      {customs.length ? (
        <Section title="Your models">
          {customs.map((model) => (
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

      <Section title="Landmarks">
        {LANDMARKS.map((model) => (
          <Item
            key={model.key}
            name={model.name}
            detail={`${model.size} · ${model.released}`}
            title={model.title}
            onOpen={() => openModel(model.source)}
          />
        ))}
      </Section>
    </SideView>
  );
}
