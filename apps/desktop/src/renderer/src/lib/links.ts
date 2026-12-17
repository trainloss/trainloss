import type { MouseEvent } from 'react';
import { invoke } from './bridge';

/** Opens web links in rendered HTML in the browser; other links do nothing. */
export function openLinks(event: MouseEvent<HTMLElement>): void {
  const anchor = (event.target as HTMLElement).closest('a');
  if (!anchor) return;
  event.preventDefault();
  const href = anchor.getAttribute('href') ?? '';
  if (/^https?:\/\//i.test(href)) void invoke('shell:openExternal', href);
}
