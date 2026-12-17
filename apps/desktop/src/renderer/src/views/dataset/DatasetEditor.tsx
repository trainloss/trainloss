import { formatDatasetSize, type DocumentedDataset } from '@trainloss/models';
import { invoke } from '../../lib/bridge';
import { EmptyState } from '../../ui/EmptyState';
import { compositionRows, documentedDataset, type CompositionRow } from './composition';
import styles from './DatasetEditor.module.css';

function share(value: number): string {
  if (value < 0.001) return '<0.1%';
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
}

function documents(value: number): string {
  return formatDatasetSize(value, 'documents').replace(' documents', '');
}

/** One bar per component, longest first, with the size and share written out. */
function CompositionBars({
  dataset,
  rows,
}: {
  dataset: DocumentedDataset;
  rows: CompositionRow[];
}) {
  const largest = rows[0]?.share ?? 1;
  return (
    <ol className={styles.bars} aria-label={`${dataset.measure} by component`}>
      {rows.map((row) => (
        <li key={row.name}>
          <span className={styles.barLabel} title={row.name}>
            {row.name}
          </span>
          <span className={styles.barTrack}>
            <span
              className={styles.bar}
              style={{ width: `${Math.max(0.5, (row.share / largest) * 100)}%` }}
            />
          </span>
          <span className={styles.barValue}>{formatDatasetSize(row.size, dataset.unit)}</span>
          <span className={styles.barShare}>{share(row.share)}</span>
        </li>
      ))}
    </ol>
  );
}

function CompositionTable({
  dataset,
  rows,
}: {
  dataset: DocumentedDataset;
  rows: CompositionRow[];
}) {
  const hasWeight = rows.some((row) => row.weight !== undefined);
  const hasEpochs = rows.some((row) => row.epochs !== undefined);
  const hasDocuments = rows.some((row) => row.documents !== undefined);
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">Component</th>
          <th scope="col">{dataset.measure}</th>
          <th scope="col">Share</th>
          {hasWeight ? <th scope="col">Mixture weight</th> : null}
          {hasEpochs ? <th scope="col">{dataset.epochsLabel ?? 'Epochs'}</th> : null}
          {hasDocuments ? <th scope="col">Documents</th> : null}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.name}>
            <th scope="row">{row.name}</th>
            <td>{formatDatasetSize(row.size, dataset.unit)}</td>
            <td>{share(row.share)}</td>
            {hasWeight ? <td>{row.weight === undefined ? '' : share(row.weight)}</td> : null}
            {hasEpochs ? <td>{row.epochs ?? ''}</td> : null}
            {hasDocuments ? (
              <td>{row.documents === undefined ? '' : documents(row.documents)}</td>
            ) : null}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Documented({ dataset }: { dataset: DocumentedDataset }) {
  const rows = compositionRows(dataset);
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h2 className={styles.title}>{dataset.name}</h2>
        <dl className={styles.facts}>
          <div>
            <dt>Total</dt>
            <dd>{formatDatasetSize(dataset.total, dataset.unit)}</dd>
          </div>
          <div>
            <dt>Components</dt>
            <dd>{rows.length}</dd>
          </div>
          <div>
            <dt>Year</dt>
            <dd>{dataset.year}</dd>
          </div>
          <div>
            <dt>License</dt>
            <dd>{dataset.license}</dd>
          </div>
          <div>
            <dt>Repository</dt>
            <dd>{dataset.id}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>
              <a
                href={dataset.source.url}
                onClick={(event) => {
                  event.preventDefault();
                  void invoke('shell:openExternal', dataset.source.url);
                }}
              >
                {dataset.source.label}
              </a>
            </dd>
          </div>
        </dl>
      </header>
      {rows.length > 1 ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>{dataset.measure} by component</h3>
          <CompositionBars dataset={dataset} rows={rows} />
        </section>
      ) : null}
      <section className={styles.section}>
        <h3 className={styles.heading}>Components</h3>
        <CompositionTable dataset={dataset} rows={rows} />
      </section>
    </div>
  );
}

export function DatasetEditor({ source }: { source: string }) {
  const dataset = documentedDataset(source);
  if (!dataset) return <EmptyState message="Dataset not found" />;
  return <Documented dataset={dataset} />;
}
