import { MessageSquarePlus } from 'lucide-react';
import { parsePaperKey } from '@shared/papers';
import { useEditors } from '../../state/editors';
import { Button } from '../../ui/Button';
import { referencePdf } from '../agent/store';
import type { OwnEntry } from './own';
import { Facts, RevealButton } from './parts';
import styles from './Search.module.css';

/** Something TrainLoss has that is not on the Hub, or whose place there is not known. */
export function OwnView({ entry }: { entry: OwnEntry }) {
  const ref = entry.kind === 'papers' ? parsePaperKey(entry.id) : null;
  return (
    <article className={styles.view}>
      <header className={styles.head}>
        <h2>{entry.name}</h2>
        <p>{entry.place}</p>
        <div className={styles.actions}>
          <Button variant="primary" onClick={() => useEditors.getState().open(entry.open)}>
            {ref ? 'Open PDF' : 'Open'}
          </Button>
          {ref ? (
            <Button onClick={() => referencePdf({ kind: 'paper', ref }, entry.name)}>
              <MessageSquarePlus size={14} strokeWidth={1.8} />
              Ask the agent
            </Button>
          ) : null}
          <span className={styles.icons}>
            {entry.path ? <RevealButton path={entry.path} /> : null}
          </span>
        </div>
      </header>
      {entry.about ? <p className={styles.about}>{entry.about}</p> : null}
      <section className={styles.section} aria-label="Facts">
        <Facts rows={[...entry.rows, entry.path ? ['Folder', entry.path] : null]} />
      </section>
    </article>
  );
}
