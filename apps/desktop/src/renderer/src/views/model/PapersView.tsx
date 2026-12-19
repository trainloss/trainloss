import { paperPdf, type Paper } from '@trainloss/models';
import { Copy, MessageSquarePlus } from 'lucide-react';
import { paperKey, type PaperRef } from '@shared/papers';
import { errorMessage, invoke } from '../../lib/bridge';
import { papersOfSource, paperRef, useCustomModels } from '../../state/custom-models';
import { useEditors } from '../../state/editors';
import { notify } from '../../state/notifications';
import { IconButton } from '../../ui/IconButton';
import { referencePdf } from '../agent/store';
import styles from './ModelEditor.module.css';

function citation(paper: Paper): string {
  return `${paper.authors} (${paper.year}). ${paper.title}. ${paper.venue}.${paper.identifier ? ` ${paper.identifier}` : ''}`;
}

/** Opens a paper in the PDF viewer, downloading its open copy the first time. */
export function openPaper(ref: PaperRef, title: string): void {
  useEditors.getState().open({ kind: 'paper', key: paperKey(ref), title });
}

function PaperItem({
  paper,
  paperRef: ref,
  readable,
}: {
  paper: Paper;
  paperRef: PaperRef;
  readable: boolean;
}) {
  return (
    <li className={styles.paper}>
      <h4>
        {readable ? (
          <button
            type="button"
            className={styles.paperTitle}
            onClick={() => openPaper(ref, paper.title)}
          >
            {paper.title}
          </button>
        ) : (
          paper.title
        )}
      </h4>
      <p>
        {paper.authors}, {paper.year}
      </p>
      <p>
        {paper.venue}
        {paper.identifier ? ` · ${paper.identifier}` : ''}
        {readable ? '' : ' · No open copy'}
      </p>
      <p>{paper.contribution}</p>
      <div className={styles.paperActions}>
        {readable ? (
          <IconButton
            label="Ask the agent"
            size="sm"
            onClick={() => referencePdf({ kind: 'paper', ref }, paper.title)}
          >
            <MessageSquarePlus size={13} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        <IconButton
          label="Copy citation"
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
      </div>
    </li>
  );
}

/**
 * The research that introduced a model and the work it was built on, oldest first. A
 * paper with an open copy opens in the PDF viewer from its title and can be attached to a
 * message for the agent; the identifiers (arXiv numbers and DOIs) find the others.
 */
export function PapersSection({ source }: { source: string }) {
  // Model entries made from papers come from the main process.
  const customs = useCustomModels((state) => state.models);
  const found = papersOfSource(source);
  if (!found) return null;
  const owner = customs.find((model) => model.id === found.owner) ?? null;
  const item = (paper: Paper) => {
    const ref = paperRef(paper.id, found.owner);
    const readable = Boolean(paperPdf(paper)) || (owner?.kept.includes(paper.id) ?? false);
    return <PaperItem key={paper.id} paper={paper} paperRef={ref} readable={readable} />;
  };
  return (
    <section className={styles.section} aria-label="Papers">
      <h3 className={styles.heading}>Papers</h3>
      <h4 className={styles.subheading}>Introduced in</h4>
      <ul className={styles.papers}>{found.papers.introduced.map(item)}</ul>
      {found.papers.foundations.length ? (
        <>
          <h4 className={styles.subheading}>Built on</h4>
          <ul className={styles.papers}>{found.papers.foundations.map(item)}</ul>
        </>
      ) : null}
    </section>
  );
}
