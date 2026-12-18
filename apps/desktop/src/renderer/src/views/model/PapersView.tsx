import { papersFor, type Paper } from '@trainloss/models';
import { Copy } from 'lucide-react';
import { errorMessage, invoke } from '../../lib/bridge';
import { notify } from '../../state/notifications';
import { IconButton } from '../../ui/IconButton';
import styles from './PapersView.module.css';

function citation(paper: Paper): string {
  return `${paper.authors} (${paper.year}). ${paper.title}. ${paper.venue}.${paper.identifier ? ` ${paper.identifier}` : ''}`;
}

function PaperCard({ paper, lead }: { paper: Paper; lead?: boolean }) {
  return (
    <article className={styles.card} data-lead={lead || undefined}>
      <div className={styles.year}>{paper.year}</div>
      <div className={styles.body}>
        <h4>{paper.title}</h4>
        <p className={styles.authors}>{paper.authors}</p>
        <p className={styles.venue}>
          {paper.venue}
          {paper.identifier ? <span className={styles.identifier}>{paper.identifier}</span> : null}
        </p>
        <p className={styles.contribution}>{paper.contribution}</p>
      </div>
      <IconButton
        label="Copy the citation"
        size="sm"
        onClick={() =>
          invoke('clipboard:write', citation(paper)).then(
            () => notify('Copied the citation'),
            (error: unknown) => notify(errorMessage(error), 'error'),
          )
        }
      >
        <Copy size={13} strokeWidth={1.8} />
      </IconButton>
    </article>
  );
}

/** The research that introduced a model and the work it was built on. */
export function PapersView({ modelId, name }: { modelId: string; name: string }) {
  const papers = papersFor(modelId);
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h2>Papers</h2>
        <p>
          The research that introduced {name}, and the earlier work its design rests on, oldest
          first. The identifiers (arXiv numbers and DOIs) find each paper in any library or search
          engine.
        </p>
      </header>
      {papers ? (
        <>
          <section className={styles.section}>
            <h3>Introduced in</h3>
            {papers.introduced.map((paper) => (
              <PaperCard key={paper.id} paper={paper} lead />
            ))}
          </section>
          {papers.foundations.length ? (
            <section className={styles.section}>
              <h3>Built on</h3>
              <ol className={styles.timeline}>
                {papers.foundations.map((paper) => (
                  <li key={paper.id}>
                    <PaperCard paper={paper} />
                  </li>
                ))}
              </ol>
            </section>
          ) : null}
        </>
      ) : (
        <p className={styles.empty}>
          TrainLoss has no record of the papers behind this model. Its model card or config usually
          names them.
        </p>
      )}
    </div>
  );
}
