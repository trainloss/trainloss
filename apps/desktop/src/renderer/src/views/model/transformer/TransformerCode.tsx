import {
  transformerCode,
  transformerNotebookJson,
  type TransformerCodePlan,
} from '@trainloss/models';
import { Copy, FileCode2, FolderOpen } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage, invoke } from '../../../lib/bridge';
import type { TransformerAblations } from '../../../state/model-edits';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import styles from '../network/Code.module.css';
import { engineSource } from '../weights';

function slugOf(text: string): string {
  return (
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'model'
  );
}

interface Props {
  info: ModelInfo | null;
  title: string;
  /** Hub repository from the source, used before the model's files are read. */
  repo: string | null;
  causal: boolean;
  overrides: Record<string, unknown>;
  ablations: TransformerAblations;
  text: string;
  changes: string[];
  ablationLines: string[];
}

/** A transformer as Hugging Face code, with the edits and ablations from the Edit tab. */
export function TransformerCode({
  info,
  title,
  repo,
  causal,
  overrides,
  ablations,
  text,
  changes,
  ablationLines,
}: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [writing, setWriting] = useState(false);
  const source = info ? engineSource(info) : null;
  const reference = source ? (source.kind === 'hub' ? source.repo : source.path) : repo;
  const revision = source?.kind === 'hub' && source.revision !== 'main' ? source.revision : null;

  const plan = useMemo((): TransformerCodePlan | null => {
    if (!reference) return null;
    return {
      title: changes.length || ablationLines.length ? `${title}, edited` : title,
      reference,
      revision,
      overrides,
      ablations,
      text,
      causal,
      changes,
      ablationLines,
    };
  }, [reference, revision, title, overrides, ablations, text, causal, changes, ablationLines]);
  const code = useMemo(() => (plan ? transformerCode(plan) : ''), [plan]);

  const createNotebook = async () => {
    if (!plan || !workspace) return;
    setWriting(true);
    try {
      const separator = workspace.root.includes('\\') ? '\\' : '/';
      const base = slugOf(title);
      let folderName = base;
      try {
        const existing = new Set(
          (await invoke('fs:list', `${workspace.root}${separator}notebooks`)).map(
            (entry) => entry.name,
          ),
        );
        for (let n = 2; existing.has(folderName); n += 1) folderName = `${base}-${n}`;
      } catch {
        // No notebooks folder yet.
      }
      const folder = `${workspace.root}${separator}notebooks${separator}${folderName}`;
      const notebookPath = `${folder}${separator}${base}.ipynb`;
      await invoke('fs:writeFiles', [
        { path: notebookPath, text: transformerNotebookJson(plan) },
        ...(causal ? [{ path: `${folder}${separator}train.txt`, text: `${text.trim()}\n` }] : []),
      ]);
      useEditors.getState().open({ kind: 'file', path: notebookPath });
      notify(`Created notebooks${separator}${folderName}${separator}${base}.ipynb`);
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      setWriting(false);
    }
  };

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div>
          <h2>Code</h2>
          <p>
            Hugging Face Transformers code for the model as the Edit tab has it: the checkpoint, or
            an untrained copy with your settings, with the same skipped layers and silenced heads,
            run on the text from the Pass tab.
          </p>
        </div>
        <div className={styles.actions}>
          <button
            type="button"
            className={styles.secondary}
            disabled={!code}
            onClick={() =>
              invoke('clipboard:write', code).then(
                () => notify('Copied the code'),
                (error: unknown) => notify(errorMessage(error), 'error'),
              )
            }
          >
            <Copy size={14} strokeWidth={1.8} />
            Copy code
          </button>
          {workspace ? (
            <button
              type="button"
              className={styles.primary}
              disabled={!plan || writing}
              onClick={() => void createNotebook()}
            >
              <FileCode2 size={14} strokeWidth={1.8} />
              {writing ? 'Creating…' : 'Create notebook'}
            </button>
          ) : (
            <button
              type="button"
              className={styles.primary}
              onClick={() =>
                useWorkspace
                  .getState()
                  .open()
                  .catch((error: unknown) => notify(errorMessage(error), 'error'))
              }
            >
              <FolderOpen size={14} strokeWidth={1.8} />
              Open a folder for notebooks
            </button>
          )}
        </div>
      </header>

      <section className={styles.facts}>
        <div>
          <span>Loads</span>
          <strong>{reference ?? 'Reading the model…'}</strong>
        </div>
        <div>
          <span>Weights</span>
          <strong>{Object.keys(overrides).length ? 'Untrained' : 'Checkpoint'}</strong>
        </div>
        <div>
          <span>Changes</span>
          <strong>{changes.length}</strong>
        </div>
        <div>
          <span>Ablations</span>
          <strong>{ablationLines.length}</strong>
        </div>
      </section>

      <section className={styles.notebook}>
        <h3>The notebook</h3>
        <ol>
          <li>
            {Object.keys(overrides).length
              ? 'Builds the model from the checkpoint’s configuration with your changed settings, untrained.'
              : 'Loads the checkpoint and its tokenizer.'}
          </li>
          {ablationLines.length ? (
            <li>Adds hooks that skip layers and switch off heads, as in the app.</li>
          ) : null}
          <li>Runs the text from the Pass tab and prints the most likely next tokens.</li>
          {causal ? <li>Writes on from the text, one token at a time.</li> : null}
          {causal ? (
            <li>
              A training loop over train.txt (saved next to it with the Pass text; put your own
              lines in).
            </li>
          ) : null}
        </ol>
        {workspace ? (
          <p className={styles.where}>
            Saved to notebooks/{slugOf(title)} in {workspace.name}, and opened in a tab.
          </p>
        ) : null}
      </section>

      {changes.length || ablationLines.length ? (
        <ul className={styles.changes}>
          {changes.map((line) => (
            <li key={line}>{line}</li>
          ))}
          {ablationLines.map((line) => (
            <li key={line} data-ablation>
              {line}
            </li>
          ))}
        </ul>
      ) : null}

      {code ? (
        <pre className={styles.code}>
          <code>{code}</code>
        </pre>
      ) : null}
    </div>
  );
}
