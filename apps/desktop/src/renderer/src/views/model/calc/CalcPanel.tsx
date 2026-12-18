import katex from 'katex';
import 'katex/dist/katex.min.css';
import { X } from 'lucide-react';
import { useMemo, type ReactNode } from 'react';
import styles from './CalcPanel.module.css';
import type { CalcLine } from './tex';

/** TeX rendered once per string; the same lines come back as a pass is stepped through. */
const rendered = new Map<string, string>();

function renderTex(tex: string): string {
  let html = rendered.get(tex);
  if (html === undefined) {
    html = katex.renderToString(tex, {
      displayMode: true,
      throwOnError: false,
      output: 'html',
      strict: 'ignore',
    });
    if (rendered.size > 800) rendered.clear();
    rendered.set(tex, html);
  }
  return html;
}

/** One calculation, a step to a line, each with what it does beneath it. */
export function MathLines({ lines }: { lines: CalcLine[] }) {
  const html = useMemo(() => lines.map((line) => renderTex(line.tex)), [lines]);
  return (
    <ol className={styles.lines}>
      {lines.map((line, index) => (
        <li key={index}>
          {/* KaTeX writes the markup from the app's own TeX, never from page input. */}
          <div className={styles.math} dangerouslySetInnerHTML={{ __html: html[index]! }} />
          {line.note ? <p className={styles.note}>{line.note}</p> : null}
        </li>
      ))}
    </ol>
  );
}

/**
 * A calculation shown in place, beside the number it explains: a title, the steps one
 * per line, and anything else that helps, such as a picker for another unit.
 */
export function CalcPanel({
  title,
  subtitle,
  lines,
  children,
  onClose,
}: {
  title: string;
  subtitle?: string;
  lines: CalcLine[];
  children?: ReactNode;
  onClose(): void;
}) {
  return (
    <section className={styles.panel} aria-label={`How ${title} is calculated`} data-keep-in-view>
      <header className={styles.header}>
        <div>
          {subtitle ? <p className={styles.subtitle}>{subtitle}</p> : null}
          <h4 className={styles.title}>{title}</h4>
        </div>
        <button type="button" className={styles.close} aria-label="Close" onClick={onClose}>
          <X size={13} strokeWidth={2} />
        </button>
      </header>
      <MathLines lines={lines} />
      {children}
    </section>
  );
}
