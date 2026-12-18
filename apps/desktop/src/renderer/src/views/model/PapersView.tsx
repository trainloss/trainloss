import { papersFor, type Paper } from '@trainloss/models';
import { Copy } from 'lucide-react';
import { errorMessage, invoke } from '../../lib/bridge';
import { notify } from '../../state/notifications';
import { IconButton } from '../../ui/IconButton';
import styles from './ModelEditor.module.css';

function citation(paper: Paper): string {
  return `${paper.authors} (${paper.year}). ${paper.title}. ${paper.venue}.${paper.identifier ? ` ${paper.identifier}` : ''}`;
}

function PaperItem({ paper }: { paper: Paper }) {
  return (
    <li className={styles.paper}>
      <h4>{paper.title}</h4>
      <p>
        {paper.authors}, {paper.year}
      </p>
      <p>
        {paper.venue}
        {paper.identifier ? ` · ${paper.identifier}` : ''}
      </p>
      <p>{paper.contribution}</p>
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
    </li>
  );
}

/**
 * The research that introduced a model and the work it was built on, oldest first. The
 * identifiers (arXiv numbers and DOIs) find each paper in any library or search engine.
 */
export function PapersSection({ modelId }: { modelId: string }) {
  const papers = papersFor(modelId);
  if (!papers) return null;
  return (
    <section className={styles.section} aria-label="Papers">
      <h3 className={styles.heading}>Papers</h3>
      <h4 className={styles.subheading}>Introduced in</h4>
      <ul className={styles.papers}>
        {papers.introduced.map((paper) => (
          <PaperItem key={paper.id} paper={paper} />
        ))}
      </ul>
      {papers.foundations.length ? (
        <>
          <h4 className={styles.subheading}>Built on</h4>
          <ul className={styles.papers}>
            {papers.foundations.map((paper) => (
              <PaperItem key={paper.id} paper={paper} />
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}
