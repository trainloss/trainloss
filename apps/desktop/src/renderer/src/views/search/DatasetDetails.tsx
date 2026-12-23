import { Download as DownloadIcon, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  licenseName,
  rowCategoryName,
  taskName,
  type HubDataset,
  type HubDatasetDetails,
  type HubFailure,
  type LocalDataset,
} from '@shared/hub';
import { errorMessage, invoke } from '../../lib/bridge';
import { count, formatBytes } from '../../lib/format';
import { relativeTo } from '../../lib/paths';
import { useDownloads } from '../../state/downloads';
import { useEditors } from '../../state/editors';
import { useLibrary } from '../../state/library';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { Select } from '../../ui/Select';
import { RowsTable } from '../dataset/RowsTable';
import { useRows } from '../dataset/useRows';
import { DownloadProgress } from '../../workbench/DownloadProgress';
import { Card } from './Card';
import { DownloadDataset } from './DownloadDataset';
import { languageName, MODALITIES } from './filters';
import { Links, removeFromDisk } from './links';
import { askForDataset } from './open';
import type { OwnEntry } from './own';
import {
  CopyButton,
  Facts,
  Failure,
  NeedsAccess,
  RepositoryName,
  RevealButton,
  Waiting,
  type DetailProps,
} from './parts';
import styles from './Search.module.css';
import { openSearch, useSearch } from './store';
import { useHub } from './useHub';
import { compact, dayOf } from './words';

function openDataset(path: string) {
  useEditors.getState().open({ kind: 'dataset', source: path });
}

/** The parts of the dataset that are on this computer. */
function Here({ datasets }: { datasets: readonly LocalDataset[] }) {
  const root = useWorkspace((state) => state.workspace?.root ?? null);
  return (
    <section className={styles.section} aria-label="On this computer">
      <h3 className={styles.heading}>On this computer</h3>
      <ul className={styles.copies}>
        {datasets.map((dataset) => (
          <li key={dataset.path}>
            <button type="button" onClick={() => openDataset(dataset.path)}>
              {(root && dataset.place === 'project' && relativeTo(root, dataset.path)) ||
                dataset.path}
            </button>
            <span>
              {count(dataset.files)} {dataset.files === 1 ? 'file' : 'files'},{' '}
              {formatBytes(dataset.bytes)}
            </span>
            <RevealButton path={dataset.path} />
            <IconButton
              label="Remove from this computer"
              onClick={() =>
                void removeFromDisk('dataset', dataset.path, dataset.name, dataset.bytes)
              }
            >
              <Trash2 size={14} strokeWidth={1.8} />
            </IconButton>
          </li>
        ))}
      </ul>
    </section>
  );
}

function DatasetActions({
  id,
  details,
  here,
  own,
}: {
  id: string;
  details: HubDatasetDetails | null;
  here: readonly LocalDataset[];
  own: OwnEntry | null;
}) {
  const items = useDownloads((state) => state.items);
  const downloads = items.filter(
    (item) => item.kind === 'dataset' && item.repository === id && item.state !== 'done',
  );
  const first = here[0];
  return (
    <>
      <div className={styles.actions}>
        {first ? (
          <Button variant="primary" onClick={() => openDataset(first.path)}>
            Open
          </Button>
        ) : null}
        <Button
          variant={first ? 'secondary' : 'primary'}
          disabled={!details?.subsets.length}
          onClick={() => askForDataset(id)}
        >
          <DownloadIcon size={14} strokeWidth={1.8} />
          {first ? 'Download more' : 'Download'}
        </Button>
        {own && !own.path ? (
          <Button onClick={() => useEditors.getState().open(own.open)}>Composition</Button>
        ) : null}
        <span className={styles.icons}>
          <CopyButton text={id} label="Copy name" />
        </span>
      </div>
      {downloads.map((download) => (
        <div key={download.id} className={styles.download}>
          {download.title === id.split('/').pop() ? null : <strong>{download.title}</strong>}
          <DownloadProgress download={download} />
        </div>
      ))}
    </>
  );
}

const toFailure = (error: unknown) => ({
  ok: false as const,
  failure: { kind: 'other', message: errorMessage(error) } satisfies HubFailure as HubFailure,
});

/** The rows of a dataset on the Hub, with menus for its subsets and splits. */
function Rows({ details }: { details: HubDatasetDetails }) {
  const [place, setPlace] = useState({ id: '', subset: '', split: '' });
  const chosen = place.id === details.id ? place : null;
  const { subsets } = details;
  const subset =
    subsets.find(({ name }) => name === (chosen?.subset ?? 'default')) ?? subsets[0] ?? null;
  const split =
    subset?.splits.find(({ name }) => name === (chosen?.split || 'train')) ??
    subset?.splits[0] ??
    null;
  const rows = useRows<HubFailure>(
    subset && split ? JSON.stringify([details.id, subset.name, split.name]) : null,
    (offset, text) =>
      invoke('hub:rows', {
        dataset: details.id,
        subset: subset!.name,
        split: split!.name,
        offset,
        text,
      }).catch(toFailure),
  );
  if (!subset || !split) return null;
  return (
    <RowsTable
      rows={rows}
      searchable
      controls={
        <>
          {subsets.length > 1 ? (
            <Select
              label="Subset"
              value={subset.name}
              options={subsets.map(({ name }) => ({ value: name, label: name }))}
              onChange={(name) => setPlace({ id: details.id, subset: name, split: '' })}
            />
          ) : null}
          {subset.splits.length > 1 ? (
            <Select
              label="Split"
              value={split.name}
              options={subset.splits.map(({ name, rows: size }) => ({
                value: name,
                label: size ? `${name} (${compact(size)})` : name,
              }))}
              onChange={(name) => setPlace({ id: details.id, subset: subset.name, split: name })}
            />
          ) : null}
        </>
      }
    >
      {rows.failure ? <Failure failure={rows.failure} onRetry={rows.retry} /> : null}
    </RowsTable>
  );
}

const modalityName = (id: string) =>
  MODALITIES.find(({ value }) => value === id)?.label ?? taskName(id);

/** A format as people write it: json is JSON. */
const formatName = (id: string) => (/^(csv|json|xml)$/.test(id) ? id.toUpperCase() : taskName(id));

function rowsFact(details: HubDatasetDetails): string | null {
  if (details.rowCount) {
    return details.partial ? `Over ${count(details.rowCount)}` : count(details.rowCount);
  }
  return details.rows ? rowCategoryName(details.rows) : null;
}

/** A dataset on the Hub: its rows, its facts, and its card. */
export function HubDatasetView({ id, own, listed }: DetailProps<HubDataset>) {
  const {
    value: details,
    failure,
    retry,
  } = useHub(`dataset ${id}`, () => invoke('hub:dataset', id));
  const asking = useSearch((state) => state.asking);
  const library = useLibrary((state) => state.datasets);
  const name = details?.id ?? id;
  const about = details ?? listed;
  const here = useMemo(
    () => library.filter(({ repository }) => repository === name),
    [library, name],
  );
  return (
    <article className={styles.view}>
      <header className={styles.head}>
        <h2>
          <RepositoryName id={name} />
        </h2>
        {about ? (
          <p>
            {[
              about.task ? taskName(about.task) : null,
              about.updated ? `Updated ${dayOf(about.updated)}` : null,
            ]
              .filter(Boolean)
              .join(' · ')}
          </p>
        ) : null}
        <DatasetActions id={name} details={details} here={here} own={own} />
      </header>
      {here.length ? <Here datasets={here} /> : null}
      {failure && !(own && failure.kind === 'offline') ? (
        <Failure failure={failure} onRetry={retry} />
      ) : null}
      {failure && own ? (
        <section className={styles.section} aria-label="Facts">
          <Facts rows={own.rows} />
        </section>
      ) : null}
      {!details && !failure ? <Waiting lines={8} label="Reading the dataset" /> : null}
      {details ? (
        <>
          {details.description ? <p className={styles.about}>{details.description}</p> : null}
          <section className={styles.section} aria-label="Rows">
            {details.locked ? (
              <NeedsAccess
                reason={details.locked}
                address={`https://huggingface.co/datasets/${name}`}
              />
            ) : details.problem ? (
              <div className={styles.failure}>
                <p>{details.problem}.</p>
              </div>
            ) : (
              <Rows details={details} />
            )}
          </section>
          <section className={styles.section} aria-label="Facts">
            <Facts
              rows={[
                ['Rows', rowsFact(details)],
                ['Size', details.bytes ? formatBytes(details.bytes) : null],
                ['License', details.license ? licenseName(details.license) : 'Not given'],
                ['Holds', details.modalities.map(modalityName).join(', ')],
                ['Files', details.formats.map(formatName).join(', ')],
                [
                  'Languages',
                  details.languages.length > 6
                    ? `${details.languages.slice(0, 6).map(languageName).join(', ')} and ${details.languages.length - 6} more`
                    : details.languages.map(languageName).join(', '),
                ],
                ['Downloads in 30 days', compact(details.downloads)],
                ['Likes', compact(details.likes)],
                details.papers.length
                  ? ['Papers', <Links key="papers" ids={details.papers} kind="papers" />]
                  : null,
              ]}
            />
            <button
              type="button"
              className={styles.more}
              onClick={() => openSearch({ kind: 'models', related: `dataset:${name}` })}
            >
              Models trained on this dataset
            </button>
          </section>
          <Card kind="dataset" id={name} revision={details.revision} />
        </>
      ) : null}
      {details && asking === name ? (
        <DownloadDataset
          details={details}
          subset={
            (details.subsets.find((subset) => subset.name === 'default') ?? details.subsets[0])
              ?.name ?? 'default'
          }
          onClose={() => useSearch.setState({ asking: null })}
        />
      ) : null}
    </article>
  );
}
