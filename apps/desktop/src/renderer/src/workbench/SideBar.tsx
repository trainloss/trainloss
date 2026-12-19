import type { ReactNode } from 'react';
import { useLayout, type SideView } from '../state/layout';
import { Explorer } from '../views/explorer/Explorer';
import { GitView } from '../views/git/GitView';
import { DatasetsView } from '../views/datasets/DatasetsView';
import { ModelsView } from '../views/models/ModelsView';
import { RunsView } from '../views/runs/RunsView';
import styles from './SideBar.module.css';

const TITLES: Record<SideView, string> = {
  explorer: 'Explorer',
  git: 'Source control',
  models: 'Models',
  datasets: 'Datasets',
  runs: 'Runs',
};

function viewContent(view: SideView): ReactNode {
  switch (view) {
    case 'explorer':
      return <Explorer />;
    case 'git':
      return <GitView />;
    case 'models':
      return <ModelsView />;
    case 'datasets':
      return <DatasetsView />;
    case 'runs':
      return <RunsView />;
  }
}

export function SideBar() {
  const view = useLayout((state) => state.sideView);

  return (
    <aside className={styles.side} aria-label={TITLES[view]}>
      <header className={styles.header}>
        <h2 className={styles.title}>{TITLES[view]}</h2>
      </header>
      <div className={styles.body}>{viewContent(view)}</div>
    </aside>
  );
}
