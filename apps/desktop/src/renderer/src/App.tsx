import styles from './App.module.css';

export function App() {
  return (
    <div className={styles.app} data-platform={window.trainloss.platform}>
      <header className={styles.titleBar}>TrainLoss</header>
      <main className={styles.body} />
    </div>
  );
}
