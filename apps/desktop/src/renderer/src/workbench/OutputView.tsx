import { useLayoutEffect, useRef } from 'react';
import { useOutput } from '../state/output';
import { EmptyState } from '../ui/EmptyState';
import { VirtualList } from '../ui/VirtualList';
import styles from './OutputView.module.css';

const ROW_HEIGHT = 18;

export function OutputView() {
  const lines = useOutput((state) => state.lines);
  const list = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  // Follow new lines while the view is scrolled to the end.
  useLayoutEffect(() => {
    const element = list.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [lines]);

  if (lines.length === 0) return <EmptyState message="No output" />;

  return (
    <VirtualList
      listRef={list}
      className={styles.output}
      items={lines}
      rowHeight={ROW_HEIGHT}
      role="log"
      aria-label="Output"
      onScrollCapture={(event) => {
        const element = event.currentTarget;
        pinned.current =
          element.scrollHeight - element.scrollTop - element.clientHeight < ROW_HEIGHT;
      }}
      renderRow={(line, index) => (
        <div key={index} className={styles.line}>
          {line}
        </div>
      )}
    />
  );
}
