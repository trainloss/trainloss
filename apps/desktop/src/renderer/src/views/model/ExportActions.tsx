import { ChevronDown, ChevronRight, Copy, FileCode2, FolderOpen } from 'lucide-react';
import { useState } from 'react';
import { errorMessage, invoke } from '../../lib/bridge';
import { notify } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import type { DetailRow } from './describe';
import { Rows } from './InspectorParts';
import styles from './ModelEditor.module.css';

interface Props {
  /** The generated code, or null while there is none. */
  code: string | null;
  error: string | null;
  writing: boolean;
  onNotebook(): void;
  rows: DetailRow[];
  /** What the notebook holds, one line per part. */
  notebook: string[];
  /** Where the notebook goes, in words, once a folder is open. */
  where: string | null;
}

/**
 * The model as code: copied, written as a notebook in the open folder, or read here. The
 * code carries every change and ablation made in the panel.
 */
export function ExportActions({ code, error, writing, onNotebook, rows, notebook, where }: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [showCode, setShowCode] = useState(false);
  const [showNotebook, setShowNotebook] = useState(false);

  return (
    <section className={styles.section} aria-label="Export">
      <h3 className={styles.heading}>Export</h3>
      <p className={styles.note}>
        PyTorch code for the model as it stands, with your changes and ablations.
      </p>
      {error ? <p className={styles.error}>{error}</p> : null}
      <div className={styles.actions}>
        {workspace ? (
          <button
            type="button"
            className={styles.primary}
            disabled={!code || writing}
            onClick={onNotebook}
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
                .catch((reason: unknown) => notify(errorMessage(reason), 'error'))
            }
          >
            <FolderOpen size={14} strokeWidth={1.8} />
            Open a folder
          </button>
        )}
        <button
          type="button"
          className={styles.secondary}
          disabled={!code}
          onClick={() => {
            if (!code) return;
            invoke('clipboard:write', code).then(
              () => notify('Copied the model code'),
              (reason: unknown) => notify(errorMessage(reason), 'error'),
            );
          }}
        >
          <Copy size={14} strokeWidth={1.8} />
          Copy code
        </button>
      </div>
      <Rows rows={rows} />
      <button
        type="button"
        className={styles.disclosure}
        aria-expanded={showNotebook}
        onClick={() => setShowNotebook((value) => !value)}
      >
        {showNotebook ? (
          <ChevronDown size={13} strokeWidth={1.8} />
        ) : (
          <ChevronRight size={13} strokeWidth={1.8} />
        )}
        What the notebook holds
      </button>
      {showNotebook ? (
        <ol className={styles.notebookList}>
          {notebook.map((line) => (
            <li key={line}>{line}</li>
          ))}
          {where ? <li className={styles.note}>Saved to {where}, and opened in a tab.</li> : null}
          {!workspace ? (
            <li className={styles.note}>Open a folder first; the notebook goes in it.</li>
          ) : null}
        </ol>
      ) : null}
      <button
        type="button"
        className={styles.disclosure}
        aria-expanded={showCode}
        disabled={!code}
        onClick={() => setShowCode((value) => !value)}
      >
        {showCode ? (
          <ChevronDown size={13} strokeWidth={1.8} />
        ) : (
          <ChevronRight size={13} strokeWidth={1.8} />
        )}
        The code
      </button>
      {showCode && code ? (
        <pre className={styles.code}>
          <code>{code}</code>
        </pre>
      ) : null}
    </section>
  );
}
