import { useEffect, useLayoutEffect, useRef } from 'react';
import { holdLinks } from '../../lib/links';
import { loadPictures } from './pictures';
import styles from './RichHtml.module.css';
import type * as Typeset from './typeset';

let typesetter: typeof Typeset | null = null;

/** Sets the formulas in `root`. One that cannot be read keeps showing its source. */
function setFormulas(root: HTMLElement): void {
  const formulas = root.querySelectorAll<HTMLElement>('[data-math]');
  if (!formulas.length) return;
  if (!typesetter) {
    // KaTeX loads with the first formula.
    void import('./typeset').then((module) => {
      typesetter = module;
      if (root.isConnected) setFormulas(root);
    });
    return;
  }
  for (const formula of formulas) {
    const html = typesetter.typeset(
      formula.dataset['math']!,
      formula.dataset['display'] !== undefined,
    );
    if (html === null) continue;
    formula.innerHTML = html;
    formula.dataset['set'] = '';
  }
}

/** Shows HTML from `render.ts`, which is sanitized, with its formulas and pictures. */
export function RichHtml({
  html,
  folder,
  className,
  onDoubleClick,
}: {
  html: string;
  /** Where pictures named by file are looked for. */
  folder: string | null;
  className?: string;
  onDoubleClick?(): void;
}) {
  const root = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => setFormulas(root.current!), [html]);
  useEffect(() => loadPictures(root.current!, folder), [html, folder]);
  return (
    <div
      ref={root}
      className={className ? `${styles.rich} ${className}` : styles.rich}
      onClick={holdLinks}
      onDoubleClick={onDoubleClick}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
