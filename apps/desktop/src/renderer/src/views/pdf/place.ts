/** A point of a page, and where in the view it is. */
export interface Place {
  page: number;
  /** From the page's left and top, in shares of its width and height. */
  x: number;
  y: number;
  /** From the view's left and top, in pixels. */
  left: number;
  top: number;
}

/** The point of a page that is at `left` and `top` in the view, or null without pages. */
export function placeAt(root: HTMLElement, left: number, top: number): Place | null {
  const view = root.getBoundingClientRect();
  const hosts = [...root.querySelectorAll<HTMLElement>('[data-host]')];
  const at = view.top + top;
  // In a gap between two pages, the place is on the one below.
  const host = hosts.find((page) => page.getBoundingClientRect().bottom >= at) ?? hosts.at(-1);
  if (!host) return null;
  const box = host.getBoundingClientRect();
  return {
    page: Number(host.dataset['host']),
    x: (view.left + left - box.left) / box.width,
    y: (at - box.top) / box.height,
    left,
    top,
  };
}

/** Scrolls so a place is where it was in the view. */
export function showPlace(root: HTMLElement, place: Place): void {
  const hosts = root.querySelectorAll('[data-host]');
  const host = hosts[Math.min(place.page, hosts.length) - 1];
  if (!host) return;
  const view = root.getBoundingClientRect();
  const box = host.getBoundingClientRect();
  root.scrollTop += box.top + place.y * box.height - view.top - place.top;
  root.scrollLeft += box.left + place.x * box.width - view.left - place.left;
}
