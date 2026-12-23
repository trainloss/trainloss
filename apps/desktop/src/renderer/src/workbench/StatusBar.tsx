import { ArrowDown, ArrowUp, GitBranch } from 'lucide-react';
import { executeCommand } from '../commands/registry';
import { useGit } from '../state/git';
import { useLayout } from '../state/layout';
import { useEngine } from '../state/engine';
import { ENCODING_NAMES, useStatus } from '../state/status';
import { DownloadsItem } from './DownloadsItem';
import styles from './StatusBar.module.css';
import { tip } from '../ui/Tooltip';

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
      {...tip(title, { side: 'top' })}
      onClick={() => void executeCommand('view.output')}
    >
      <span className={styles.dot} aria-hidden />
      {label}
    </button>
  );
}

const STOPPED = {
  merge: 'merging',
  rebase: 'rebasing',
  'cherry-pick': 'cherry-picking',
  revert: 'reverting',
};

/** The branch, commits to push and pull, and a stopped merge; opens Source Control. */
function GitItem() {
  const view = useGit((state) => state.overview);
  const busy = useGit((state) => state.busy);
  if (view?.state !== 'ready') return null;
  const name = view.branch ?? view.head ?? 'detached';
  const title = [
    view.branch ? `Branch ${view.branch}` : `Detached at ${view.head ?? '?'}`,
    view.upstream ? `${view.ahead} to push and ${view.behind} to pull on ${view.upstream}` : null,
    busy,
  ]
    .filter(Boolean)
    .join('. ');
  return (
    <button
      type="button"
      className={styles.item}
      {...tip(title, { side: 'top' })}
      onClick={() => useLayout.setState({ sideView: 'git', sideVisible: true })}
    >
      <GitBranch size={12} strokeWidth={2} aria-hidden />
      {name}
      {view.stopped ? <span className={styles.warn}>{STOPPED[view.stopped.op]}</span> : null}
      {view.upstream && (view.ahead || view.behind) ? (
        <span className={styles.sync}>
          {view.behind ? (
            <>
              <ArrowDown size={11} strokeWidth={2} aria-label="to pull" />
              {view.behind}
            </>
          ) : null}
          {view.ahead ? (
            <>
              <ArrowUp size={11} strokeWidth={2} aria-label="to push" />
              {view.ahead}
            </>
          ) : null}
        </span>
      ) : null}
      {busy ? <span className={styles.muted}>{busy}</span> : null}
    </button>
  );
}

export function StatusBar() {
  const language = useStatus((state) => state.language);
  const encoding = useStatus((state) => state.encoding);
  return (
    <footer className={styles.bar} aria-label="Status">
      <div className={styles.group}>
        <EngineItem />
        <GitItem />
        <DownloadsItem className={styles.item} />
      </div>
      <div className={styles.group}>
        <CursorPosition />
        {encoding && encoding !== 'utf-8' ? (
          <span className={styles.item}>{ENCODING_NAMES[encoding]}</span>
        ) : null}
        {language ? <span className={styles.item}>{language}</span> : null}
      </div>
    </footer>
  );
}
