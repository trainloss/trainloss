import { executeCommand } from '../commands/registry';
import { useEngine } from '../state/engine';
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

const ENGINE_LABELS = {
  stopped: 'Engine stopped',
  starting: 'Engine starting',
  running: 'Engine running',
  error: 'Engine error',
} as const;

function EngineItem() {
  const engine = useEngine();
  const label =
    engine.state === 'running' && engine.pythonVersion
      ? `Python ${engine.pythonVersion}`
      : ENGINE_LABELS[engine.state];
  const title = engine.error ?? engine.interpreter ?? ENGINE_LABELS[engine.state];
  return (
    <button
      type="button"
      className={styles.item}
      data-state={engine.state}
      title={title}
      onClick={() => void executeCommand('view.output')}
    >
      <span className={styles.dot} aria-hidden />
      {label}
    </button>
  );
}

export function StatusBar() {
  const language = useStatus((state) => state.language);
  return (
    <footer className={styles.bar} aria-label="Status">
      <div className={styles.group}>
        <EngineItem />
      </div>
      <div className={styles.group}>
        <CursorPosition />
        {language ? <span className={styles.item}>{language}</span> : null}
      </div>
    </footer>
  );
}
