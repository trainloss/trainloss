import { Search } from 'lucide-react';
import { openSearch } from '../search/store';
import styles from './ModelEditor.module.css';

/** Opens the Search page at a model on the Hugging Face Hub: its card, license and files. */
export function ShowInSearch({ repo }: { repo: string | null }) {
  if (!repo) return null;
  return (
    <div className={styles.toggles}>
      <button
        type="button"
        className={styles.toggle}
        onClick={() => openSearch({ kind: 'models', id: repo })}
      >
        <Search size={13} strokeWidth={1.8} />
        Show in Search
      </button>
    </div>
  );
}
