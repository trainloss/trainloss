import { formatShare } from './composition';
import styles from './DatasetEditor.module.css';
import { tip } from '../../ui/Tooltip';

/** One bar per row, longest first, with the value and share written out. */
export function Bars({
  rows,
  format,
  label,
}: {
  rows: { name: string; value: number; share: number }[];
  format(value: number): string;
  label: string;
}) {
  const largest = Math.max(...rows.map((row) => row.share), 0) || 1;
  return (
    <ol className={styles.bars} aria-label={label}>
      {rows.map((row) => (
        <li key={row.name}>
          <span className={styles.barLabel} {...tip(row.name, { overflow: true })}>
            {row.name}
          </span>
          <span className={styles.barTrack}>
            <span
              className={styles.bar}
              style={{ width: `${Math.max(0.5, (row.share / largest) * 100)}%` }}
            />
          </span>
          <span className={styles.barValue}>{format(row.value)}</span>
          <span className={styles.barShare}>{formatShare(row.share)}</span>
        </li>
      ))}
    </ol>
  );
}
