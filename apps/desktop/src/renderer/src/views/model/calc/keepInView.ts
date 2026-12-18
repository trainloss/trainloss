import { useEffect, type RefObject } from 'react';

const MARGIN = 10;

/** The box around an element and every descendant marked `data-keep-in-view`. */
function extent(element: HTMLElement): {
  left: number;
  top: number;
  right: number;
  bottom: number;
} {
  const box = element.getBoundingClientRect();
  let { left, top, right, bottom } = box;
  for (const part of element.querySelectorAll<HTMLElement>('[data-keep-in-view]')) {
    const rect = part.getBoundingClientRect();
    if (!rect.width && !rect.height) continue;
    left = Math.min(left, rect.left);
    top = Math.min(top, rect.top);
    right = Math.max(right, rect.right);
    bottom = Math.max(bottom, rect.bottom);
  }
  return { left, top, right, bottom };
}

/**
 * Keeps an element written into a 3D view inside that view, clear of the panels along
 * its edges, together with any descendants marked `data-keep-in-view` that stick out of
 * it, and above keys marked `data-keep-clear` along the bottom of the view. The scene
 * moves the element as the camera moves, so it is checked every frame
 * while `active`. When there is too little room, the left and top edges win, so the
 * heading stays in view.
 */
export function useKeepInView(ref: RefObject<HTMLElement | null>, active = true): void {
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    if (!active) {
      element.style.translate = '';
      element.style.removeProperty('--keep-shrink');
      return;
    }
    let frame = 0;
    let dx = 0;
    let dy = 0;
    let shrink = 0;
    const tick = () => {
      const canvas = element.closest<HTMLElement>('[data-scene-canvas]');
      if (canvas && element.isConnected) {
        const view = canvas.getBoundingClientRect();
        const inset = (side: string) => Number(canvas.dataset[side] ?? 0) || 0;
        const box = extent(element);
        const left = box.left - dx;
        const right = box.right - dx;
        const top = box.top - dy;
        const bottom = box.bottom - dy;
        const minX = view.left + inset('insetLeft') + MARGIN;
        const maxX = view.right - inset('insetRight') - MARGIN;
        const minY = view.top + inset('insetTop') + MARGIN;
        let maxY = view.bottom - inset('insetBottom') - MARGIN;
        // Keys along the bottom of the view, such as a color scale, stay readable.
        for (const clear of canvas.querySelectorAll<HTMLElement>('[data-keep-clear]')) {
          const rect = clear.getBoundingClientRect();
          const across = rect.left < right && rect.right > left;
          if (rect.height && across && rect.top > (top + bottom) / 2)
            maxY = Math.min(maxY, rect.top - MARGIN);
        }
        // Too tall for the room: parts that can scroll, such as a calculation, give up
        // the difference through --keep-shrink. It settles over a frame or two.
        const over = bottom - top - (maxY - minY);
        if (over > 1 || (over < -1 && shrink > 0)) {
          shrink = Math.max(0, Math.round(shrink + over));
          element.style.setProperty('--keep-shrink', `${shrink}px`);
        }
        let x = 0;
        let y = 0;
        if (right > maxX) x = maxX - right;
        if (left + x < minX) x = minX - left;
        if (bottom > maxY) y = maxY - bottom;
        if (top + y < minY) y = minY - top;
        if (Math.abs(x - dx) > 0.5 || Math.abs(y - dy) > 0.5) {
          dx = x;
          dy = y;
          element.style.translate = `${Math.round(dx)}px ${Math.round(dy)}px`;
        }
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      element.style.translate = '';
      element.style.removeProperty('--keep-shrink');
    };
  }, [ref, active]);
}
