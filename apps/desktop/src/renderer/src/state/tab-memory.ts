import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useState,
  type RefObject,
  type SetStateAction,
} from 'react';

/**
 * What the view of a tab comes back to. Only the active tab is mounted, so a view leaves its
 * zoom, its place in a document and the like here. A tab's memory goes when it closes.
 */
const memory = new Map<string, Map<string, unknown>>();

/** Follows the open tabs: makes room for new ones and forgets the closed ones. */
export function keepTabs(ids: string[]): void {
  const open = new Set(ids);
  for (const id of memory.keys()) if (!open.has(id)) memory.delete(id);
  for (const id of open) if (!memory.has(id)) memory.set(id, new Map());
}

/** Hands on the memory of a tab whose file was renamed. */
export function moveTabMemory(from: string, to: string): void {
  const kept = memory.get(from);
  if (!kept) return;
  memory.delete(from);
  memory.set(to, kept);
}

/** The tab a view is in, which EditorHost provides. */
export const TabContext = createContext<string | null>(null);

export function recall<T>(tab: string | null, name: string): { value: T } | null {
  const kept = tab === null ? undefined : memory.get(tab);
  return kept?.has(name) ? { value: kept.get(name) as T } : null;
}

export function remember(tab: string | null, name: string, value: unknown): void {
  if (tab !== null) memory.get(tab)?.set(name, value);
}

/** Like useState, for a value the view still has when its tab is shown again. */
export function useTabState<T>(
  name: string,
  initial: T | (() => T),
): [T, (next: SetStateAction<T>) => void] {
  const tab = useContext(TabContext);
  const [value, setValue] = useState<T>(() => {
    const kept = recall<T>(tab, name);
    if (kept) return kept.value;
    return initial instanceof Function ? initial() : initial;
  });
  useEffect(() => remember(tab, name, value), [tab, name, value]);
  return [value, setValue];
}

/** Like useRef, for a value the view still has when its tab is shown again. */
export function useTabRef<T>(name: string, initial: T): { current: T } {
  const tab = useContext(TabContext);
  const [ref] = useState(() => {
    const kept = recall<{ current: T }>(tab, name)?.value ?? { current: initial };
    remember(tab, name, kept);
    return kept;
  });
  return ref;
}

/** How long a view may take to grow as tall as it was, in milliseconds. */
const GROW_MS = 5000;
/** How long its height has to stay the same before it counts as grown. */
const SETTLE_MS = 300;

/**
 * Brings an element of the view back to where it was scrolled. What it holds can load or be
 * measured after the tab is shown, so the place is held until the height settles or the
 * user moves. `name` tells apart the places of a view that has several.
 */
export function useTabScroll(
  target: RefObject<HTMLElement | null>,
  shown = true,
  name = 'scroll',
): void {
  const tab = useContext(TabContext);
  useLayoutEffect(() => {
    const element = target.current;
    if (!shown || !element) return;
    const place = recall<{ top: number; left: number }>(tab, name)?.value;
    let frame = 0;
    const release = () => {
      cancelAnimationFrame(frame);
      frame = 0;
    };
    if (place) {
      const start = performance.now();
      let height = -1;
      let since = start;
      const hold = () => {
        const now = performance.now();
        if (element.scrollHeight !== height) {
          height = element.scrollHeight;
          since = now;
        }
        element.scrollTo({ ...place, behavior: 'instant' });
        const there = Math.abs(element.scrollTop - place.top) < 1;
        const settled = there && now - since > SETTLE_MS;
        frame = settled || now - start > GROW_MS ? 0 : requestAnimationFrame(hold);
      };
      hold();
    }
    const onScroll = () => {
      if (frame) return;
      remember(tab, name, { top: element.scrollTop, left: element.scrollLeft });
    };
    const moves = ['wheel', 'pointerdown', 'keydown'] as const;
    element.addEventListener('scroll', onScroll, { passive: true });
    for (const move of moves) element.addEventListener(move, release, { passive: true });
    return () => {
      release();
      element.removeEventListener('scroll', onScroll);
      for (const move of moves) element.removeEventListener(move, release);
    };
  }, [tab, target, shown, name]);
}
