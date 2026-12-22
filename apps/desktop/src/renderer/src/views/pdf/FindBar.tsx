import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { count } from '../../lib/format';
import { IconButton } from '../../ui/IconButton';
import styles from './FindBar.module.css';
import type { PdfFind } from './usePdfFind';

function found({ options, index, total, done }: PdfFind): string {
  if (!options.query.trim()) return '';
  if (!total) return done ? 'No matches' : 'Searching';
  return index < 0 ? `${count(total)} matches` : `${count(index + 1)} of ${count(total)}`;
}

/** Finds text in the PDF, along the bottom of the view as in the code editor. */
export function FindBar({ find, onClose }: { find: PdfFind; onClose(): void }) {
  const input = useRef<HTMLInputElement>(null);
  const { asked, options, setOptions, total } = find;

  useEffect(() => {
    input.current?.focus();
    input.current?.select();
  }, [asked]);

  return (
    <div
      className={styles.bar}
      role="search"
      onKeyDown={(event) => {
        if (event.key !== 'Escape') return;
        event.preventDefault();
        onClose();
      }}
    >
      <input
        ref={input}
        className={styles.query}
        value={options.query}
        placeholder="Find"
        aria-label="Find"
        spellCheck={false}
        onChange={(event) => setOptions({ ...options, query: event.target.value })}
        onKeyDown={(event) => {
          if (event.key !== 'Enter' || event.nativeEvent.isComposing) return;
          event.preventDefault();
          if (event.shiftKey) find.previous();
          else find.next();
        }}
      />
      <button type="button" className={styles.button} disabled={!total} onClick={find.next}>
        Next
      </button>
      <button type="button" className={styles.button} disabled={!total} onClick={find.previous}>
        Previous
      </button>
      <label className={styles.option}>
        <input
          type="checkbox"
          checked={options.matchCase}
          onChange={(event) => setOptions({ ...options, matchCase: event.target.checked })}
        />
        Match case
      </label>
      <label className={styles.option}>
        <input
          type="checkbox"
          checked={options.wholeWord}
          onChange={(event) => setOptions({ ...options, wholeWord: event.target.checked })}
        />
        Whole word
      </label>
      <span className={styles.found} aria-live="polite">
        {found(find)}
      </span>
      <IconButton label="Close" keys="Esc" tooltipSide="top" size="sm" onClick={onClose}>
        <X size={14} strokeWidth={1.8} />
      </IconButton>
    </div>
  );
}
