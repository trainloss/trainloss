import styles from './TitleBar.module.css';

export function TitleBar({ title }: { title: string }) {
  return (
    <header className={styles.bar} data-platform={window.trainloss.platform}>
      <div className={styles.title}>{title}</div>
    </header>
  );
}
