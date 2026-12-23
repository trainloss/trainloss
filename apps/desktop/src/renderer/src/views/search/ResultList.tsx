import { formatParameters } from '@trainloss/models';
import { ArrowBigUp, Check, Download as DownloadIcon, Heart, Lock } from 'lucide-react';
import { memo, useEffect, useRef, type ReactNode } from 'react';
import {
  licenseName,
  modelDownloadId,
  modelFit,
  rowCategoryName,
  type Download,
  type HubDataset,
  type HubModel,
  type HubPaper,
  type HubSort,
} from '@shared/hub';
import { formatBytes } from '../../lib/format';
import { progressOf, useDownloads } from '../../state/downloads';
import { useLibrary } from '../../state/library';
import { useTabScroll } from '../../state/tab-memory';
import { Button } from '../../ui/Button';
import { tip } from '../../ui/Tooltip';
import { MODALITIES } from './filters';
import { rowId, sameDetail, type Found } from './found';
import { openResult } from './open';
import { parametersOnHub, type OwnEntry } from './own';
import { Failure, RepositoryName } from './parts';
import styles from './Search.module.css';
import { choose, searchAgain, searchMore, setFilters, useSearch, type Detail } from './store';
import { ago, authorList, compact, dayOf } from './words';

const joined = (...facts: (string | null | undefined | false)[]) =>
  facts.filter(Boolean).join(' · ');

/** The number results are ordered by, so the order explains itself. */
function Metric({ item, sort }: { item: HubModel | HubDataset; sort: HubSort }) {
  if (sort === 'updated') return <>{ago(item.updated)}</>;
  const [Icon, value, label] =
    sort === 'likes'
      ? ([Heart, item.likes, 'likes'] as const)
      : ([DownloadIcon, item.downloads, 'downloads in 30 days'] as const);
  return (
    <>
      <Icon size={11} strokeWidth={2} aria-hidden />
      {compact(value)}
      <span className={styles.hidden}> {label}</span>
    </>
  );
}

const FITS = { runs: 'Runs', opens: 'View only', closed: 'Cannot open' } as const;

/** Whether a repository is here, on its way, or behind its author's terms. */
function Presence({
  here,
  download,
  gated,
  tone,
  children,
}: {
  here: boolean;
  download: Download | undefined;
  gated: boolean;
  tone?: 'good';
  /** What is said of one that is not here. */
  children: ReactNode;
}) {
  if (download && (download.state === 'running' || download.state === 'waiting')) {
    return <span className={styles.state}>{Math.floor(progressOf(download) * 100)}%</span>;
  }
  if (here) {
    return (
      <span className={styles.state} data-tone="good">
        <Check size={12} strokeWidth={2.4} aria-hidden />
        Downloaded
      </span>
    );
  }
  return (
    <span className={styles.state} data-tone={tone}>
      {gated ? <Lock size={11} strokeWidth={2} aria-label="Needs access" /> : null}
      {children}
    </span>
  );
}

function ModelRow({ model, sort }: { model: HubModel; sort: HubSort }) {
  const here = useLibrary((state) => state.models.some((local) => local.repository === model.id));
  const download = useDownloads((state) =>
    state.items.find(({ id }) => id === modelDownloadId(model.id)),
  );
  const fit = modelFit(model);
  const parameters = parametersOnHub(model);
  return (
    <>
      <span className={styles.name}>
        <RepositoryName id={model.id} />
      </span>
      <span className={styles.metric}>
        <Metric item={model} sort={sort} />
      </span>
      <span className={styles.line}>
        {joined(
          parameters ? formatParameters(parameters) : null,
          model.type,
          model.license && licenseName(model.license),
        ) || 'No details given'}
      </span>
      <Presence
        here={here}
        download={download}
        gated={model.gated}
        {...(fit === 'runs' ? { tone: 'good' as const } : {})}
      >
        {FITS[fit]}
      </Presence>
    </>
  );
}

function DatasetRow({ dataset, sort }: { dataset: HubDataset; sort: HubSort }) {
  const here = useLibrary((state) =>
    state.datasets.some((local) => local.repository === dataset.id),
  );
  const download = useDownloads((state) =>
    state.items.find(
      ({ kind, repository, state: now }) =>
        kind === 'dataset' && repository === dataset.id && now !== 'done',
    ),
  );
  const holds = dataset.modalities
    .flatMap((id) => MODALITIES.find(({ value }) => value === id)?.label ?? [])
    .slice(0, 2)
    .join(', ');
  return (
    <>
      <span className={styles.name}>
        <RepositoryName id={dataset.id} />
      </span>
      <span className={styles.metric}>
        <Metric item={dataset} sort={sort} />
      </span>
      <span className={styles.line}>
        {joined(
          dataset.rows && `${rowCategoryName(dataset.rows)} rows`,
          holds,
          dataset.license && licenseName(dataset.license),
        ) || 'No details given'}
      </span>
      <Presence here={here} download={download} gated={dataset.gated}>
        {dataset.bytes ? formatBytes(dataset.bytes) : null}
      </Presence>
    </>
  );
}

function PaperRow({ paper }: { paper: HubPaper }) {
  return (
    <>
      <span className={styles.title}>{paper.title}</span>
      <span className={styles.line}>
        {joined(authorList(paper.authors, 2), dayOf(paper.published))}
      </span>
      {paper.upvotes ? (
        <span className={styles.state}>
          <ArrowBigUp size={13} strokeWidth={1.8} aria-hidden />
          {compact(paper.upvotes)}
          <span className={styles.hidden}> upvotes</span>
        </span>
      ) : null}
    </>
  );
}

function OwnRow({ entry }: { entry: OwnEntry }) {
  return (
    <>
      <span className={entry.kind === 'papers' ? styles.title : styles.name} data-wide>
        {entry.hub === entry.name ? <RepositoryName id={entry.name} /> : entry.name}
      </span>
      <span className={styles.line}>{joined(...entry.facts)}</span>
      <span className={styles.state} data-tone={entry.path ? 'good' : undefined}>
        {entry.place}
      </span>
    </>
  );
}

const Row = memo(function Row({
  detail,
  selected,
  paper,
  text,
  children,
}: {
  detail: Detail;
  selected: boolean;
  paper: boolean;
  /** The whole name, for when it does not fit. */
  text: string;
  children: ReactNode;
}) {
  return (
    <div
      role="option"
      id={rowId(detail)}
      aria-selected={selected}
      className={styles.row}
      data-paper={paper || undefined}
      {...tip(text, { overflow: true, side: 'right' })}
      // The search field keeps the focus, so typing and the arrow keys go on working.
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => choose(detail)}
      onDoubleClick={() => openResult(detail)}
    >
      {children}
    </div>
  );
});

/** Asks for the next page as the end of the list comes near. */
function More({ state }: { state: 'ready' | 'more' }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const element = end.current;
    if (!element || state === 'more') return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry?.isIntersecting) searchMore();
      },
      { root: element.closest('[role="listbox"]'), rootMargin: '600px 0px' },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [state]);
  return (
    <div ref={end}>
      <Skeleton rows={state === 'more' ? 3 : 1} />
    </div>
  );
}

function Skeleton({ rows }: { rows: number }) {
  return (
    <div className={styles.skeleton} aria-hidden>
      {Array.from({ length: rows }, (_, index) => (
        <div key={index}>
          <span />
          <span />
        </div>
      ))}
    </div>
  );
}

const EMPTY = {
  models: 'No models found',
  datasets: 'No datasets found',
  papers: 'No papers found',
} as const;

/** What was found, on this computer first and then on Hugging Face. */
export function ResultList({
  found,
  selected,
  hidden,
  onExpand,
}: {
  found: Found;
  selected: Detail | null;
  /** Covered by the details in a narrow page. */
  hidden: boolean;
  onExpand(): void;
}) {
  const kind = useSearch((state) => state.kind);
  const text = useSearch((state) => state.text);
  const list = useSearch((state) => state.lists[state.kind]);
  const sort = useSearch((state) => state.filters[state.kind].sort);
  const scroller = useRef<HTMLDivElement>(null);
  // Each kind has its own list, and its own place in it.
  useTabScroll(scroller, !hidden, `scroll ${kind}`);
  // Another search starts from the top, and more of the same one does not move the list.
  const answers = useRef(list.answers);
  useEffect(() => {
    if (answers.current !== list.answers) scroller.current?.scrollTo({ top: 0 });
    answers.current = list.answers;
  }, [list.answers]);

  const { own, ownTotal, hub } = found;
  const loading = list.state === 'loading' || list.state === 'idle';
  const paper = kind === 'papers';
  return (
    <div
      ref={scroller}
      id="search-results"
      role="listbox"
      aria-label="Results"
      aria-busy={loading}
      tabIndex={-1}
      hidden={hidden}
      className={styles.results}
    >
      {own.length ? (
        <div role="group" aria-label="On this computer">
          <div className={styles.group}>On this computer</div>
          {own.map((entry) => {
            const detail: Detail = { kind: entry.kind, from: 'own', id: entry.id };
            return (
              <Row
                key={entry.id}
                detail={detail}
                selected={sameDetail(selected, detail)}
                paper={paper}
                text={entry.name}
              >
                <OwnRow entry={entry} />
              </Row>
            );
          })}
          {ownTotal > own.length ? (
            <button type="button" className={styles.expand} onClick={onExpand}>
              Show all {ownTotal}
            </button>
          ) : null}
        </div>
      ) : null}
      <div
        role="group"
        aria-label="Hugging Face"
        data-stale={(loading && hub.length > 0) || undefined}
      >
        <div className={styles.group}>
          {paper && !text.trim() ? 'Trending on Hugging Face' : 'Hugging Face'}
        </div>
        {hub.map((result) => {
          const detail: Detail = { kind: result.kind, from: 'hub', id: result.item.id };
          return (
            <Row
              key={result.item.id}
              detail={detail}
              selected={sameDetail(selected, detail)}
              paper={paper}
              text={result.kind === 'papers' ? result.item.title : result.item.id}
            >
              {result.kind === 'models' ? (
                <ModelRow model={result.item} sort={sort} />
              ) : result.kind === 'datasets' ? (
                <DatasetRow dataset={result.item} sort={sort} />
              ) : (
                <PaperRow paper={result.item} />
              )}
            </Row>
          );
        })}
        {loading && !hub.length ? <Skeleton rows={8} /> : null}
        {list.failure ? <Failure failure={list.failure} onRetry={searchAgain} /> : null}
        {list.state === 'ready' && !hub.length && !list.next ? (
          <p className={styles.none} role="status">
            {own.length ? 'Nothing else found' : EMPTY[kind]}
          </p>
        ) : null}
        {found.hidden && !loading ? (
          <div className={styles.left}>
            <span>
              {found.hidden}{' '}
              {useSearch.getState().filters.models.show === 'runs'
                ? 'left out that TrainLoss cannot run'
                : 'left out: converted copies and formats TrainLoss cannot read'}
            </span>
            <Button onClick={() => setFilters({ show: 'all' })}>Show</Button>
          </div>
        ) : null}
        {list.next && (list.state === 'ready' || list.state === 'more') ? (
          <More state={list.state} />
        ) : null}
      </div>
    </div>
  );
}
