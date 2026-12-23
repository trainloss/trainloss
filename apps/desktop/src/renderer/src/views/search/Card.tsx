import { useMemo } from 'react';
import { hubTarget } from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { renderCard } from '../notebook/render';
import { RichHtml } from '../notebook/RichHtml';
import { cardPicture } from './card-pictures';
import { Failure, Waiting } from './parts';
import styles from './Search.module.css';
import { follow } from './store';
import { useHub } from './useHub';

/** The card its author wrote for a repository: its README, with links that stay in the app. */
export function Card({
  kind,
  id,
  revision,
}: {
  kind: 'model' | 'dataset';
  id: string;
  revision: string;
}) {
  const card = useHub(`card ${kind} ${id} ${revision}`, () =>
    invoke('hub:card', kind, id, revision),
  );
  const files = `/${kind === 'dataset' ? 'datasets/' : ''}${id}/resolve/${revision}/`;
  const html = useMemo(
    () => (card.value ? renderCard(card.value, (source) => cardPicture(source, files)) : null),
    [card.value, files],
  );
  if (card.failure) return <Failure failure={card.failure} onRetry={card.retry} />;
  if (card.loading) return <Waiting lines={6} label="Reading the card" />;
  if (!html) return null;
  return (
    <section className={styles.section} aria-label="Card">
      <h3 className={styles.heading}>{kind === 'model' ? 'Model card' : 'Dataset card'}</h3>
      {/* A link to a model, a dataset or a paper shows it here. RichHtml copies the others. */}
      <div
        onClickCapture={(event) => {
          const href = (event.target as HTMLElement).closest('a')?.getAttribute('href');
          const target = href ? hubTarget(href) : null;
          if (!target || !/^https?:/i.test(href!)) return;
          event.preventDefault();
          event.stopPropagation();
          follow({ kind: target.kind, from: 'hub', id: target.id });
        }}
      >
        <RichHtml html={html} folder={null} className={styles.card} />
      </div>
    </section>
  );
}
