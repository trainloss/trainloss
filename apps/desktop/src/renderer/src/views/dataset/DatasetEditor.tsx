import { formatDatasetSize, type DocumentedDataset } from '@trainloss/models';
import { useRef } from 'react';
import { useTabScroll } from '../../state/tab-memory';
import { EmptyState } from '../../ui/EmptyState';
import { Bars } from './Bars';
import {
  CATALOG_PREFIX,
  compositionRows,
  documentedDataset,
  formatShare,
  type CompositionRow,
} from './composition';
import { LocalDataset } from './LocalDataset';
import styles from './DatasetEditor.module.css';

/** The source's address as text, without the scheme. TrainLoss does not open web pages. */
function sourceAddress(url: string): string {
  return url.replace(/^https?:\/\//, '').replace(/\/$/, '');
}

function documents(value: number): string {
  return formatDatasetSize(value, 'documents').replace(' documents', '');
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
            <td>{formatShare(row.share)}</td>
            {hasWeight ? <td>{row.weight === undefined ? '' : formatShare(row.weight)}</td> : null}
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
  const page = useRef<HTMLDivElement>(null);
  useTabScroll(page);
  return (
    <div ref={page} className={styles.page}>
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
              {dataset.source.label}
              <span className={styles.address}>{sourceAddress(dataset.source.url)}</span>
            </dd>
          </div>
        </dl>
      </header>
      {rows.length > 1 ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>{dataset.measure} by component</h3>
          <Bars
            label={`${dataset.measure} by component`}
            rows={rows.map((row) => ({ name: row.name, value: row.size, share: row.share }))}
            format={(value) => formatDatasetSize(value, dataset.unit)}
          />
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
  if (source.startsWith(CATALOG_PREFIX)) {
    const dataset = documentedDataset(source);
    if (!dataset) return <EmptyState message="Dataset not found" />;
    return <Documented dataset={dataset} />;
  }
  return <LocalDataset path={source} />;
}
