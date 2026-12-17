import {
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type HTMLAttributes,
  type ReactNode,
  type Ref,
} from 'react';

interface VirtualListProps<T> extends Omit<HTMLAttributes<HTMLDivElement>, 'children'> {
  items: T[];
  rowHeight: number;
  renderRow(item: T, index: number): ReactNode;
  /** Extra rows rendered above and below the visible window. */
  overscan?: number;
  listRef?: Ref<HTMLDivElement>;
}

/** Renders only the rows in view, so large folders and lists stay cheap. */
export function VirtualList<T>({
  items,
  rowHeight,
  renderRow,
  overscan = 8,
  listRef,
  style,
  ...rest
}: VirtualListProps<T>) {
  const container = useRef<HTMLDivElement | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [height, setHeight] = useState(0);

  useImperativeHandle(listRef, () => container.current as HTMLDivElement, []);

  useLayoutEffect(() => {
    const element = container.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setHeight(entry.contentRect.height);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const first = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan);
  const last = Math.min(items.length, Math.ceil((scrollTop + height) / rowHeight) + overscan);
  const rows: ReactNode[] = [];
  for (let index = first; index < last; index += 1) {
    rows.push(renderRow(items[index] as T, index));
  }

  return (
    <div
      ref={container}
      style={{ ...style, overflowY: 'auto', position: 'relative' }}
      onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
      {...rest}
    >
      <div style={{ height: items.length * rowHeight, position: 'relative' }}>
        <div style={{ position: 'absolute', top: first * rowHeight, left: 0, right: 0 }}>
          {rows}
        </div>
      </div>
    </div>
  );
}
