import type { ReactNode } from 'react';
import { useLayout, type SideView } from '../state/layout';
import { EmptyState } from '../ui/EmptyState';
import { Explorer } from '../views/explorer/Explorer';
import { DatasetsView } from '../views/datasets/DatasetsView';
import { ModelsView } from '../views/models/ModelsView';
import styles from './SideBar.module.css';

const TITLES: Record<SideView, string> = {
  explorer: 'Explorer',
  models: 'Models',
  datasets: 'Datasets',
  runs: 'Runs',
};

function viewContent(view: SideView): ReactNode {
  switch (view) {
    case 'explorer':
      return <Explorer />;
    case 'models':
      return <ModelsView />;
    case 'datasets':
      return <DatasetsView />;
    case 'runs':
      return <EmptyState message="No runs" />;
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
