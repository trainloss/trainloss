import { useStatus } from '../state/status';
import styles from './StatusBar.module.css';

function CursorPosition() {
  const cursor = useStatus((state) => state.cursor);
  if (!cursor) return null;
  const selection = cursor.selected > 0 ? ` (${cursor.selected} selected)` : '';
  return (
    <span className={styles.item}>
      Ln {cursor.line}, Col {cursor.column}
      {selection}
    </span>
  );
}

export function StatusBar() {
  const language = useStatus((state) => state.language);
  return (
    <footer className={styles.bar} aria-label="Status">
      <div className={styles.group} />
      <div className={styles.group}>
        <CursorPosition />
        {language ? <span className={styles.item}>{language}</span> : null}
      </div>
    </footer>
  );
}
