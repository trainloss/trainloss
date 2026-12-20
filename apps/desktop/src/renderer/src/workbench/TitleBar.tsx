import styles from './TitleBar.module.css';

/** The TrainLoss mark: a loss curve falling toward its floor on a pair of axes. */
function Mark() {
  return (
    <svg
      className={styles.mark}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d="M3.5 3v17.5H21" />
      <path className={styles.curve} d="M7 5.5c1 5.6 3 8.9 6.3 10.3 2 .9 4.4 1.1 7.2 1.1" />
    </svg>
  );
}

export function TitleBar({ title }: { title: string }) {
  const platform = window.trainloss.platform;
  return (
    <header className={styles.bar} data-platform={platform}>
      {/* macOS keeps the window buttons where the mark would go. */}
      {platform === 'darwin' ? null : <Mark />}
      <div className={styles.title}>{title}</div>
    </header>
  );
}
