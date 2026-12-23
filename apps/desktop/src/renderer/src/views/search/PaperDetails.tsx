import { formatParameters } from '@trainloss/models';
import { FileText, MessageSquarePlus, Quote } from 'lucide-react';
import { rowCategoryName, type HubDataset, type HubModel, type HubPaper } from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { notify, notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { askAboutPaper, openArxivPaper } from './open';
import { parametersOnHub } from './own';
import { CopyButton, Facts, Failure, RepositoryName, Waiting, type DetailProps } from './parts';
import styles from './Search.module.css';
import { follow, openSearch } from './store';
import { useHub } from './useHub';
import { authorList, compact, dayOf } from './words';

/** The paper as a reference list writes it. */
export function paperCitation({ authors, published, title, id }: HubPaper): string {
  const year = published ? ` (${new Date(published).getUTCFullYear()})` : '';
  return `${authorList(authors, 6).replace(/ and \d+ more$/, ' et al.')}${year}. ${title}. arXiv:${id}`;
}

function sizeOf(item: HubModel | HubDataset): string {
  if ('rows' in item) return item.rows ? `${rowCategoryName(item.rows)} rows` : '';
  const parameters = parametersOnHub(item);
  return parameters ? formatParameters(parameters) : '';
}

function CitedBy({
  kind,
  paper,
  items,
  total,
}: {
  kind: 'models' | 'datasets';
  paper: string;
  items: readonly (HubModel | HubDataset)[];
  total: number;
}) {
  if (!items.length) return null;
  const title = kind === 'models' ? 'Models' : 'Datasets';
  return (
    <section className={styles.section} aria-label={title}>
      <h3 className={styles.heading}>{title} that cite it</h3>
      <ul className={styles.cited}>
        {items.map((item) => (
          <li key={item.id}>
            <button type="button" onClick={() => follow({ kind, from: 'hub', id: item.id })}>
              <span>
                <RepositoryName id={item.id} />
              </span>
              <small>{sizeOf(item)}</small>
            </button>
          </li>
        ))}
      </ul>
      {total > items.length ? (
        <button
          type="button"
          className={styles.more}
          onClick={() => openSearch({ kind, related: `arxiv:${paper}` })}
        >
          All {compact(total)} {kind}
        </button>
      ) : null}
    </section>
  );
}

/** A paper on arXiv: its abstract, and the models and datasets that cite it. */
export function HubPaperView({ id, own, listed }: DetailProps<HubPaper>) {
  const { value: details, failure, retry } = useHub(`paper ${id}`, () => invoke('hub:paper', id));
  // The results hold all of a paper but what cites it.
  const paper = details ?? listed;
  const title = paper?.title ?? own?.name ?? `arXiv ${id}`;
  return (
    <article className={styles.view}>
      <header className={styles.head}>
        <h2>{title}</h2>
        {paper ? (
          <p>
            {[authorList(paper.authors, 8), dayOf(paper.published)].filter(Boolean).join(' · ')}
          </p>
        ) : null}
        <div className={styles.actions}>
          <Button variant="primary" onClick={() => openArxivPaper(id, title)}>
            <FileText size={14} strokeWidth={1.8} />
            Open PDF
          </Button>
          <Button onClick={() => askAboutPaper(id, title)}>
            <MessageSquarePlus size={14} strokeWidth={1.8} />
            Ask the agent
          </Button>
          <span className={styles.icons}>
            {paper?.authors.length ? (
              <IconButton
                label="Copy citation"
                onClick={() =>
                  invoke('clipboard:write', paperCitation(paper)).then(
                    () => notify('Copied the citation'),
                    notifyError,
                  )
                }
              >
                <Quote size={14} strokeWidth={1.8} />
              </IconButton>
            ) : null}
          </span>
        </div>
      </header>
      {failure && !(own && failure.kind === 'offline') ? (
        <Failure failure={failure} onRetry={retry} />
      ) : null}
      {own?.about ? <p className={styles.about}>{own.about}</p> : null}
      {failure && own ? (
        <section className={styles.section} aria-label="Facts">
          <Facts rows={own.rows} />
        </section>
      ) : null}
      {paper?.summary ? (
        <section className={styles.section} aria-label="Abstract">
          <h3 className={styles.heading}>Abstract</h3>
          <p className={styles.abstract}>{paper.summary}</p>
        </section>
      ) : null}
      {!details && !failure ? (
        <Waiting lines={paper?.summary ? 3 : 8} label="Reading the paper" />
      ) : null}
      {details ? (
        <>
          <section className={styles.section} aria-label="Facts">
            <Facts
              rows={[
                ['Identifier', `arXiv:${id}`],
                ['Upvotes', details.upvotes ? compact(details.upvotes) : null],
              ]}
            />
            <Facts
              rows={[
                details.code
                  ? [
                      'Code',
                      <span key="code" className={styles.address}>
                        {details.code.replace(/^https?:\/\//, '')}
                        <CopyButton text={details.code} label="Copy address" />
                      </span>,
                    ]
                  : null,
              ]}
            />
          </section>
          <CitedBy kind="models" paper={id} items={details.models} total={details.modelCount} />
          <CitedBy
            kind="datasets"
            paper={id}
            items={details.datasets}
            total={details.datasetCount}
          />
        </>
      ) : null}
    </article>
  );
}
