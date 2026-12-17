import styles from './StatusBar.module.css';

export function StatusBar() {
  return (
    <footer className={styles.bar} aria-label="Status">
      <div className={styles.group} />
      <div className={styles.group} />
    </footer>
  );
}
