import { FileCode2, FolderPlus } from 'lucide-react';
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
}

/**
 * The model as code: a Python project, written where the user chooses, or a notebook in
 * the open folder. Both carry every change and ablation made in the panel.
 */
export function ExportActions({ ready, error, writing, onProject, onNotebook, rows }: Props) {
  const workspace = useWorkspace((state) => state.workspace);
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
    </section>
  );
}
