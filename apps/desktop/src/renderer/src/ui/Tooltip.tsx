import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import styles from './Tooltip.module.css';

/**
 * Tooltips for the whole app, drawn in one place. An element asks for one with attributes,
 * most easily written with `tip()`:
 *
 * - `data-tooltip`: the text, a few words without a full stop;
 * - `data-tooltip-keys`: the keyboard shortcut, shown after the text;
 * - `data-tooltip-side`: `bottom` (the default), `top`, `left` or `right`;
 * - `data-tooltip-overflow`: only while the element's own text is cut off.
 *
 * A tooltip opens when the pointer rests on its element for a moment, at once when the
 * element gets focus from the keyboard, and at once when the pointer moves straight from
 * one tooltip to the next. Pressing the element, leaving it, Escape and scrolling close it.
 */

export type TooltipSide = 'top' | 'bottom' | 'left' | 'right';

export interface TooltipOptions {
  /** The keyboard shortcut, as it is written on the keys: "Ctrl+B", "→", "Esc". */
  keys?: string | null;
  side?: TooltipSide;
  /** Shows the tooltip only while the element's text is cut off. */
  overflow?: boolean;
}

export interface TooltipAttributes {
  'data-tooltip'?: string;
  'data-tooltip-keys'?: string;
  'data-tooltip-side'?: TooltipSide;
  'data-tooltip-overflow'?: '';
}

/** The attributes that give an element a tooltip; none when there is no text. */
export function tip(
  text: string | null | undefined,
  options: TooltipOptions = {},
): TooltipAttributes {
  if (!text) return {};
  const attributes: TooltipAttributes = { 'data-tooltip': text };
  if (options.keys) attributes['data-tooltip-keys'] = options.keys;
  if (options.side) attributes['data-tooltip-side'] = options.side;
  if (options.overflow) attributes['data-tooltip-overflow'] = '';
  return attributes;
}

/** How long the pointer rests on an element before its tooltip opens. */
export const OPEN_DELAY = 500;
/** After a tooltip closes, the next one opens at once for this long. */
export const SKIP_DELAY = 300;
const GAP = 6;
const MARGIN = 8;

interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

const OPPOSITE: Record<TooltipSide, TooltipSide> = {
  top: 'bottom',
  bottom: 'top',
  left: 'right',
  right: 'left',
};

/**
 * Where a tooltip of `size` goes beside `anchor`: on the side asked for, or the opposite one
 * when it does not fit there, centred on the anchor and kept inside the window.
 */
export function placeTooltip(
  anchor: Box,
  size: { width: number; height: number },
  side: TooltipSide,
  view: { width: number; height: number },
): { left: number; top: number; side: TooltipSide } {
  const fits: Record<TooltipSide, boolean> = {
    bottom: anchor.top + anchor.height + GAP + size.height <= view.height - MARGIN,
    top: anchor.top - GAP - size.height >= MARGIN,
    right: anchor.left + anchor.width + GAP + size.width <= view.width - MARGIN,
    left: anchor.left - GAP - size.width >= MARGIN,
  };
  const chosen = fits[side] || !fits[OPPOSITE[side]] ? side : OPPOSITE[side];
  let left: number;
  let top: number;
  if (chosen === 'top' || chosen === 'bottom') {
    left = anchor.left + anchor.width / 2 - size.width / 2;
    top = chosen === 'bottom' ? anchor.top + anchor.height + GAP : anchor.top - GAP - size.height;
  } else {
    top = anchor.top + anchor.height / 2 - size.height / 2;
    left = chosen === 'right' ? anchor.left + anchor.width + GAP : anchor.left - GAP - size.width;
  }
  const clamp = (value: number, room: number) =>
    Math.max(MARGIN, Math.min(value, Math.max(MARGIN, room - MARGIN)));
  return {
    left: Math.round(clamp(left, view.width - size.width)),
    top: Math.round(clamp(top, view.height - size.height)),
    side: chosen,
  };
}

interface Shown {
  trigger: HTMLElement;
  text: string;
  keys: string | null;
  side: TooltipSide;
}

const SIDES = new Set<string>(['top', 'bottom', 'left', 'right']);
const TOOLTIP_ID = 'app-tooltip';

function triggerOf(node: EventTarget | null): HTMLElement | null {
  return node instanceof Element ? node.closest<HTMLElement>('[data-tooltip]') : null;
}

/** Whether an element's text is cut off, by its own width or by a child that ellipsizes. */
function cutOff(element: HTMLElement): boolean {
  if (element.scrollWidth > element.clientWidth + 1) return true;
  for (const child of Array.from(element.children)) {
    if (child instanceof HTMLElement && child.scrollWidth > child.clientWidth + 1) return true;
  }
  return false;
}

function read(trigger: HTMLElement): Shown | null {
  const text = trigger.dataset['tooltip']?.trim();
  if (!text) return null;
  if (trigger.hasAttribute('data-tooltip-overflow') && !cutOff(trigger)) return null;
  const side = trigger.dataset['tooltipSide'] ?? 'bottom';
  return {
    trigger,
    text,
    keys: trigger.dataset['tooltipKeys'] || null,
    side: SIDES.has(side) ? (side as TooltipSide) : 'bottom',
  };
}

/** The one tooltip of the app. Mount it once, at the root. */
export function TooltipLayer() {
  const [shown, setShown] = useState<Shown | null>(null);
  // Where the tooltip shown goes, once it has been measured.
  const [place, setPlace] = useState<{
    shown: Shown;
    left: number;
    top: number;
    side: TooltipSide;
  } | null>(null);
  const element = useRef<HTMLDivElement>(null);
  const shownRef = useRef<Shown | null>(null);

  useEffect(() => {
    let timer: number | undefined;
    /** The element the pointer or focus is on, shown or waiting to be. */
    let pending: HTMLElement | null = null;
    /** An element that was pressed: no tooltip for it until the pointer leaves it. */
    let pressed: HTMLElement | null = null;
    let closedAt = -Infinity;

    const show = (next: Shown | null) => {
      shownRef.current = next;
      setShown(next);
    };
    const open = (trigger: HTMLElement) => {
      const next = read(trigger);
      if (next) show(next);
    };
    const close = () => {
      window.clearTimeout(timer);
      pending = null;
      if (shownRef.current) {
        closedAt = performance.now();
        show(null);
      }
    };
    const schedule = (trigger: HTMLElement) => {
      window.clearTimeout(timer);
      const warm = shownRef.current !== null || performance.now() - closedAt < SKIP_DELAY;
      if (shownRef.current && shownRef.current.trigger !== trigger) {
        closedAt = performance.now();
        show(null);
      }
      pending = trigger;
      if (warm) open(trigger);
      else timer = window.setTimeout(() => open(trigger), OPEN_DELAY);
    };

    const onPointerOver = (event: PointerEvent) => {
      if (event.pointerType === 'touch') return;
      const trigger = triggerOf(event.target);
      if (trigger !== pressed) pressed = null;
      if (trigger === pending) return;
      if (!trigger || trigger === pressed) {
        close();
        return;
      }
      schedule(trigger);
    };
    const onPointerOut = (event: PointerEvent) => {
      // Leaving the window.
      if (!event.relatedTarget) {
        pressed = null;
        close();
      }
    };
    const onPointerDown = (event: PointerEvent) => {
      pressed = triggerOf(event.target);
      close();
    };
    const onFocusIn = (event: FocusEvent) => {
      const target = event.target;
      if (!(target instanceof HTMLElement) || !target.matches(':focus-visible')) return;
      const trigger = triggerOf(target);
      if (trigger && trigger !== pending) {
        window.clearTimeout(timer);
        pending = trigger;
        open(trigger);
      }
    };
    const onFocusOut = (event: FocusEvent) => {
      const current = shownRef.current;
      if (current && event.target instanceof Node && current.trigger.contains(event.target)) {
        close();
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close();
    };

    document.addEventListener('pointerover', onPointerOver, true);
    document.addEventListener('pointerout', onPointerOut, true);
    document.addEventListener('pointerdown', onPointerDown, true);
    document.addEventListener('focusin', onFocusIn, true);
    document.addEventListener('focusout', onFocusOut, true);
    document.addEventListener('keydown', onKeyDown, true);
    document.addEventListener('scroll', close, true);
    document.addEventListener('wheel', close, { capture: true, passive: true });
    window.addEventListener('blur', close);
    window.addEventListener('resize', close);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener('pointerover', onPointerOver, true);
      document.removeEventListener('pointerout', onPointerOut, true);
      document.removeEventListener('pointerdown', onPointerDown, true);
      document.removeEventListener('focusin', onFocusIn, true);
      document.removeEventListener('focusout', onFocusOut, true);
      document.removeEventListener('keydown', onKeyDown, true);
      document.removeEventListener('scroll', close, true);
      document.removeEventListener('wheel', close, true);
      window.removeEventListener('blur', close);
      window.removeEventListener('resize', close);
    };
  }, []);

  // Placed beside its element once its size is known, and kept there while it shows: the
  // element may move, change its text, or go away.
  useLayoutEffect(() => {
    if (!shown) return;
    const { trigger } = shown;
    const label = trigger.getAttribute('aria-label');
    const describe = label?.trim() !== shown.text;
    const previous = trigger.getAttribute('aria-describedby');
    if (describe) {
      trigger.setAttribute('aria-describedby', previous ? `${previous} ${TOOLTIP_ID}` : TOOLTIP_ID);
    }
    let frame = 0;
    let last = '';
    const update = () => {
      const tooltip = element.current;
      if (!trigger.isConnected || !tooltip) {
        shownRef.current = null;
        setShown(null);
        return;
      }
      const text = trigger.dataset['tooltip']?.trim();
      if (!text) {
        shownRef.current = null;
        setShown(null);
        return;
      }
      if (text !== shown.text || (trigger.dataset['tooltipKeys'] || null) !== shown.keys) {
        const next = read(trigger);
        shownRef.current = next;
        setShown(next);
        return;
      }
      const anchor = trigger.getBoundingClientRect();
      const key = `${anchor.left},${anchor.top},${anchor.width},${anchor.height},${tooltip.offsetWidth},${tooltip.offsetHeight}`;
      if (key !== last) {
        last = key;
        setPlace({
          shown,
          ...placeTooltip(
            anchor,
            { width: tooltip.offsetWidth, height: tooltip.offsetHeight },
            shown.side,
            { width: window.innerWidth, height: window.innerHeight },
          ),
        });
      }
      frame = requestAnimationFrame(update);
    };
    update();
    return () => {
      cancelAnimationFrame(frame);
      if (!describe) return;
      if (previous) trigger.setAttribute('aria-describedby', previous);
      else trigger.removeAttribute('aria-describedby');
    };
  }, [shown]);

  if (!shown) return null;
  const at = place?.shown === shown ? place : null;
  return createPortal(
    <div
      ref={element}
      id={TOOLTIP_ID}
      role="tooltip"
      className={styles.tooltip}
      data-side={at?.side ?? shown.side}
      style={at ? { left: at.left, top: at.top } : { left: 0, top: 0, visibility: 'hidden' }}
    >
      <span className={styles.text}>{shown.text}</span>
      {shown.keys ? <kbd className={styles.keys}>{shown.keys}</kbd> : null}
    </div>,
    document.body,
  );
}
