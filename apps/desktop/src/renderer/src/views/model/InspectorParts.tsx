import { visibleText } from '@trainloss/viz';
import type { DetailRow } from './describe';
import styles from './ModelEditor.module.css';

export function Rows({ rows }: { rows: DetailRow[] }) {
  return (
    <dl className={styles.rows}>
      {rows.map(([label, value]) => (
        <div key={label} className={styles.row}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Chips({
  items,
  selected,
  onSelect,
}: {
  items: { key: string; text: string; special?: boolean }[];
  selected?: number | null;
  onSelect?: (index: number) => void;
}) {
  return (
    <ul className={styles.chips}>
      {items.map((item, index) => (
        <li key={item.key}>
          {onSelect ? (
            <button
              type="button"
              className={styles.chip}
              data-special={item.special || undefined}
              aria-pressed={selected === index}
              onClick={() => onSelect(index)}
            >
              {visibleText(item.text)}
            </button>
          ) : (
            <span className={styles.chip}>{visibleText(item.text)}</span>
          )}
        </li>
      ))}
    </ul>
  );
}
