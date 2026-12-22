import { useCallback, useRef, type PointerEvent } from 'react';
import styles from './Splitter.module.css';

interface SplitterProps {
  /** 'vertical' splits columns (drag left and right); 'horizontal' splits rows. */
  orientation: 'vertical' | 'horizontal';
  /** Current size of the pane being resized, in pixels. */
  size: number;
  /** +1 when dragging right or down grows the pane, -1 when it shrinks it. */
  direction: 1 | -1;
  /** Called when a drag begins, before the sizes are measured for it. */
  onStart?(): void;
  onResize(size: number): void;
  label: string;
}

export function Splitter({
  orientation,
  size,
  direction,
  onStart,
  onResize,
  label,
}: SplitterProps) {
  const start = useRef<{ pointer: number; size: number; most: number } | null>(null);
  const isVertical = orientation === 'vertical';

  const onPointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      onStart?.();
      const splitter = event.currentTarget;
      splitter.setPointerCapture(event.pointerId);
      const { previousElementSibling: before, nextElementSibling: after } = splitter;
      const [pane, other] = direction === 1 ? [before, after] : [after, before];
      // In a small window the pane is narrower than its set size, so the drag starts from
      // what is shown and ends where the other side reaches its smallest size.
      const extent = (element: Element | null) => {
        const box = element?.getBoundingClientRect();
        return box ? (isVertical ? box.width : box.height) : 0;
      };
      const shown = extent(pane) || size;
      const style = other && getComputedStyle(other);
      const least = parseFloat((isVertical ? style?.minWidth : style?.minHeight) ?? '') || 0;
      start.current = {
        pointer: isVertical ? event.clientX : event.clientY,
        size: shown,
        most: shown + Math.max(0, extent(other) - least),
      };
    },
    [direction, isVertical, onStart, size],
  );

  const onPointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (!start.current) return;
      const pointer = isVertical ? event.clientX : event.clientY;
      const next = start.current.size + (pointer - start.current.pointer) * direction;
      onResize(Math.min(start.current.most, next));
    },
    [direction, isVertical, onResize],
  );

  const onPointerUp = useCallback(() => {
    start.current = null;
  }, []);

  return (
    <div
      role="separator"
      aria-label={label}
      aria-orientation={isVertical ? 'vertical' : 'horizontal'}
      aria-valuenow={size}
      tabIndex={-1}
      className={isVertical ? styles.vertical : styles.horizontal}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    />
  );
}
