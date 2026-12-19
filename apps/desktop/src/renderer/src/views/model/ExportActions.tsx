import { ChevronDown, ChevronRight, FileCode2, FolderPlus } from 'lucide-react';
import { useState } from 'react';
import { useWorkspace } from '../../state/workspace';
import type { DetailRow } from './describe';
import { Rows } from './InspectorParts';
import styles from './ModelEditor.module.css';
import { tip } from '../../ui/Tooltip';

interface Props {
  /** The model can be written out: its code generated without an error. */
  ready: boolean;
  error: string | null;
  writing: boolean;
  onProject(): void;
  onNotebook(): void;
  rows: DetailRow[];
  /** What the project holds, one line per part. */
  project: string[];
  /** What the notebook holds, one line per part. */
  notebook: string[];
  /** Where the notebook goes, in words, once a folder is open. */
  where: string | null;
}

/**
 * The model as code: a Python project, written where the user chooses, or a notebook in
 * the open folder. Both carry every change and ablation made in the panel.
 */
export function ExportActions({
  ready,
  error,
  writing,
  onProject,
  onNotebook,
  rows,
  project,
  notebook,
  where,
}: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [showProject, setShowProject] = useState(false);
  const [showNotebook, setShowNotebook] = useState(false);

  const disclosure = (open: boolean, toggle: () => void, label: string) => (
    <button type="button" className={styles.disclosure} aria-expanded={open} onClick={toggle}>
      {open ? (
        <ChevronDown size={13} strokeWidth={1.8} />
      ) : (
        <ChevronRight size={13} strokeWidth={1.8} />
      )}
      {label}
    </button>
  );

  return (
    <section className={styles.section} aria-label="Export">
      <h3 className={styles.heading}>Export</h3>
      <p className={styles.note}>
        The model as it stands, with your changes and ablations, as a Python project or a notebook.
      </p>
      {error ? <p className={styles.error}>{error}</p> : null}
      <div className={styles.actions}>
        <button type="button" className={styles.primary} disabled={!ready} onClick={onProject}>
          <FolderPlus size={14} strokeWidth={1.8} />
          Generate project…
        </button>
        <button
          type="button"
          className={styles.secondary}
          disabled={!ready || writing || !workspace}
          {...tip(workspace ? null : 'Open a folder first')}
          onClick={onNotebook}
        >
          <FileCode2 size={14} strokeWidth={1.8} />
          {writing ? 'Creating…' : 'Create notebook'}
        </button>
      </div>
      <Rows rows={rows} />
      {disclosure(showProject, () => setShowProject((value) => !value), 'What the project holds')}
      {showProject ? (
        <ol className={styles.notebookList}>
          {project.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ol>
      ) : null}
      {disclosure(
        showNotebook,
        () => setShowNotebook((value) => !value),
        'What the notebook holds',
      )}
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
    </section>
  );
}
