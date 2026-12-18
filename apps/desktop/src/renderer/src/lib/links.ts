import type { MouseEvent } from 'react';
import { notify } from '../state/notifications';
import { invoke } from './bridge';

/**
 * Keeps clicks on links in rendered HTML inside TrainLoss. Nothing opens in a browser:
 * a web address is copied so it can be used elsewhere, and other links do nothing.
 */
export function holdLinks(event: MouseEvent<HTMLElement>): void {
  const anchor = (event.target as HTMLElement).closest('a');
  if (!anchor) return;
  event.preventDefault();
  const href = anchor.getAttribute('href') ?? '';
  if (!/^https?:\/\//i.test(href)) return;
  invoke('clipboard:write', href).then(
    () => notify(`Copied ${href}`),
    () => undefined,
  );
}
