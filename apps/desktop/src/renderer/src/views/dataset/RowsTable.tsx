import { ChevronLeft, ChevronRight, Search } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import {
  isPictureCell,
  ROWS_PER_PAGE,
  type PictureCell,
  type TableColumn,
  type TablePage,
  type TableRow,
} from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { count } from '../../lib/format';
import { IconButton } from '../../ui/IconButton';
import { pictureBlob } from '../notebook/pictures';
import styles from './RowsTable.module.css';
import { pageOf, type RowsState } from './useRows';

/** Small pictures such as digits are drawn larger, with their own pixels showing. */
const SMALL_PICTURE = 64;

/** A picture of a row, fetched once it scrolls into view. */
function Picture({ cell }: { cell: PictureCell }) {
  const box = useRef<HTMLSpanElement>(null);
  // A picture from a local file comes with its row.
  const included = cell.src.startsWith('data:image/');
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const element = box.current;
    if (!element || included) return;
    let address: string | null = null;
    let live = true;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting) return;
      observer.disconnect();
      invoke('hub:picture', cell.src).then(
        (result) => {
          if (!live) return;
          if (!result.ok) return setFailed(true);
          address = URL.createObjectURL(pictureBlob(result.value));
          setUrl(address);
        },
        () => live && setFailed(true),
      );
    });
    observer.observe(element);
    return () => {
      live = false;
      observer.disconnect();
      if (address) URL.revokeObjectURL(address);
    };
  }, [cell.src, included]);
  const small = cell.width > 0 && cell.width <= SMALL_PICTURE;
  const size = `${cell.width} × ${cell.height}`;
  return (
    <span
      ref={box}
      className={styles.picture}
      data-small={small || undefined}
      style={{ aspectRatio: cell.width && cell.height ? cell.width / cell.height : 1 }}
    >
      {included || url ? (
        <img src={url ?? cell.src} alt={`Picture, ${size}`} />
      ) : failed ? (
        size
      ) : null}
    </span>
  );
}

function plain(value: unknown, open: boolean): string {
  if (typeof value === 'string') return value;
  return JSON.stringify(value, null, open ? 2 : undefined) ?? '';
}

function Cell({ column, value, open }: { column: TableColumn; value: unknown; open: boolean }) {
  if (value === null || value === undefined) return <span className={styles.none}>None</span>;
  switch (column.kind) {
    case 'image':
      return isPictureCell(value) ? <Picture cell={value} /> : <>{plain(value, open)}</>;
    case 'audio':
      return <span className={styles.none}>Sound</span>;
    case 'label': {
      const name = typeof value === 'number' ? column.labels?.[value] : undefined;
      return <>{name ?? plain(value, open)}</>;
    }
    case 'text':
    case 'data':
      return (
        <span className={styles.text} data-data={column.kind === 'data' || undefined}>
          {plain(value, open)}
        </span>
      );
    default:
      return <>{String(value)}</>;
  }
}

function Row({
  row,
  columns,
  open,
  onToggle,
}: {
  row: TableRow;
  columns: TableColumn[];
  open: boolean;
  onToggle(): void;
}) {
  return (
    <tr
      data-open={open || undefined}
      onClick={() => {
        // Selecting text in a row to copy it is not a click on the row.
        if (!window.getSelection()?.toString()) onToggle();
      }}
    >
      <th scope="row">
        <button
          type="button"
          aria-expanded={open}
          aria-label={`Row ${count(row.index + 1)}`}
          onClick={(event) => {
            event.stopPropagation();
            onToggle();
          }}
        >
          {count(row.index + 1)}
        </button>
      </th>
      {columns.map((column, index) => (
        <td key={column.name} data-kind={column.kind}>
          <Cell column={column} value={row.cells[index]} open={open} />
          {open && row.cut.includes(index) ? (
            <span className={styles.none}>The rest is too long to show here.</span>
          ) : null}
        </td>
      ))}
    </tr>
  );
}

function Table({ page }: { page: TablePage }) {
  const [open, setOpen] = useState<ReadonlySet<number>>(new Set());
  const toggle = (index: number) =>
    setOpen((before) => {
      const next = new Set(before);
      if (!next.delete(index)) next.add(index);
      return next;
    });
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">
            <span className={styles.hidden}>Row</span>
          </th>
          {page.columns.map((column) => (
            <th key={column.name} scope="col" data-kind={column.kind}>
              {column.name}
              <span className={styles.type}>{column.type}</span>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {page.rows.map((row) => (
          <Row
            key={row.index}
            row={row}
            columns={page.columns}
            open={open.has(row.index)}
            onToggle={() => toggle(row.index)}
          />
        ))}
      </tbody>
    </table>
  );
}

/** Jumps to a row by its number, which counts from 1. */
function GoTo({ total, onGo }: { total: number | null; onGo(row: number): void }) {
  const [draft, setDraft] = useState('');
  const row = Number(draft.replace(/[,\s]/g, ''));
  const valid = draft.trim() !== '' && Number.isInteger(row) && row >= 1;
  return (
    <form
      className={styles.goTo}
      onSubmit={(event) => {
        event.preventDefault();
        if (!valid) return;
        onGo(pageOf(row - 1, total));
        setDraft('');
      }}
    >
      <label>
        Go to row
        <input
          inputMode="numeric"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>
    </form>
  );
}

/**
 * The rows of a dataset, a page at a time. A row opens to its full text when it is clicked.
 */
export function RowsTable<F>({
  rows,
  searchable,
  controls,
  children,
}: {
  rows: RowsState<F>;
  searchable: boolean;
  /** Menus that choose which rows these are. */
  controls?: ReactNode;
  /** Shown in place of the rows, such as why there are none. */
  children?: ReactNode;
}) {
  const { page, offset, text, loading } = rows;
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => {
    scroller.current?.scrollTo({ top: 0 });
  }, [page]);
  const last = offset + (page?.rows.length ?? 0);
  const total = page?.total ?? null;
  const more = page !== null && page.rows.length === ROWS_PER_PAGE && last !== total;

  return (
    <div className={styles.rows}>
      <div className={styles.bar}>
        {controls}
        {searchable ? (
          <label className={styles.search}>
            <Search size={13} strokeWidth={1.8} aria-hidden />
            <input
              type="search"
              aria-label="Search the rows"
              placeholder="Search the rows"
              spellCheck={false}
              value={text}
              onChange={(event) => rows.search(event.target.value)}
            />
          </label>
        ) : null}
      </div>
      {children ?? (
        <div ref={scroller} className={styles.scroller} data-stale={loading || undefined}>
          {page?.rows.length ? (
            <Table key={`${offset} ${page.rows[0]?.index}`} page={page} />
          ) : (
            <p className={styles.note} role="status">
              {!page || loading
                ? 'Reading rows'
                : !text.trim()
                  ? 'No rows'
                  : page.searched
                    ? `Not in the first ${count(page.searched)} rows`
                    : 'No rows with this text'}
            </p>
          )}
        </div>
      )}
      {!children && page?.rows.length ? (
        <div className={styles.pager}>
          <span>
            {count(offset + 1)} to {count(last)}
            {total !== null ? ` of ${count(total)}` : ''}
            {page.searched ? ` in the first ${count(page.searched)} rows` : ''}
          </span>
          <IconButton
            label="Previous rows"
            size="sm"
            disabled={offset === 0}
            onClick={() => rows.goTo(offset - ROWS_PER_PAGE)}
          >
            <ChevronLeft size={15} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label="Next rows"
            size="sm"
            disabled={!more}
            onClick={() => rows.goTo(offset + ROWS_PER_PAGE)}
          >
            <ChevronRight size={15} strokeWidth={1.8} />
          </IconButton>
          {!text.trim() && (offset > 0 || more) ? <GoTo total={total} onGo={rows.goTo} /> : null}
        </div>
      ) : null}
    </div>
  );
}
