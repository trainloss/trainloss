import { useCallback, useRef, type PointerEvent } from 'react';
import styles from './Splitter.module.css';

interface SplitterProps {
  /** 'vertical' splits columns (drag left and right); 'horizontal' splits rows. */
  orientation: 'vertical' | 'horizontal';
  /** Current size of the pane being resized, in pixels. */
  size: number;
  /** +1 when dragging right or down grows the pane, -1 when it shrinks it. */
  direction: 1 | -1;
  onResize(size: number): void;
  label: string;
}

export function Splitter({ orientation, size, direction, onResize, label }: SplitterProps) {
  const start = useRef<{ pointer: number; size: number } | null>(null);
  const isVertical = orientation === 'vertical';

  const onPointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      event.currentTarget.setPointerCapture(event.pointerId);
      start.current = { pointer: isVertical ? event.clientX : event.clientY, size };
    },
    [isVertical, size],
  );

  const onPointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (!start.current) return;
      const pointer = isVertical ? event.clientX : event.clientY;
      onResize(start.current.size + (pointer - start.current.pointer) * direction);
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
