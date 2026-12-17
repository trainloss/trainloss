import {
  countParameters,
  formatParameters,
  LANDMARK_MODELS,
  specFromConfig,
} from '@trainloss/models';
import { FolderOpen, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useId, useState } from 'react';
import { hubSource, REPO_PATTERN } from '@shared/models';
import { invoke } from '../../lib/bridge';
import { basename, relativeTo } from '../../lib/paths';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import styles from './ModelsView.module.css';

const LANDMARKS = LANDMARK_MODELS.map((model) => ({
  ...model,
  size: formatParameters(countParameters(specFromConfig(model.config)).total),
}));

function openModel(source: string) {
  useEditors.getState().open({ kind: 'model', source });
}

interface Scan {
  workspace: string[];
  cache: { repo: string; path: string }[];
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className={styles.section}>
      <h3 className={styles.sectionTitle}>{title}</h3>
      <ul className={styles.list}>{children}</ul>
    </section>
  );
}

function Item({
  name,
  detail,
  title,
  onOpen,
}: {
  name: string;
  detail?: string;
  title?: string;
  onOpen(): void;
}) {
  return (
    <li>
      <button type="button" className={styles.item} title={title ?? name} onClick={onOpen}>
        <span className={styles.name}>{name}</span>
        {detail ? <span className={styles.detail}>{detail}</span> : null}
      </button>
    </li>
  );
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
    <div className={styles.view}>
      <div className={styles.actions}>
        <IconButton label="Open model folder" size="sm" onClick={() => void openFolder()}>
          <FolderOpen size={14} strokeWidth={1.8} />
        </IconButton>
        <IconButton label="Refresh" size="sm" onClick={refresh}>
          <RefreshCw size={13} strokeWidth={1.8} />
        </IconButton>
      </div>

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

      <Section title="Landmarks">
        {LANDMARKS.map((model) => (
          <Item
            key={model.id}
            name={model.name}
            detail={`${model.size} · ${model.released}`}
            title={model.id}
            onOpen={() => openModel(hubSource(model.id))}
          />
        ))}
      </Section>
    </div>
  );
}
