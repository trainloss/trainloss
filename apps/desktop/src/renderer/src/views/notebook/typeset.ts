import katex from 'katex';
import 'katex/dist/katex.min.css';

/** Formulas set before. An agent's reply is drawn again for every word that arrives. */
const done = new Map<string, string | null>();
const KEPT = 1000;

/** A formula as HTML, or null when KaTeX cannot read it. */
export function typeset(tex: string, display: boolean): string | null {
  const key = `${display ? 'display' : 'inline'} ${tex}`;
  let html = done.get(key);
  if (html === undefined) {
    try {
      // `trust` stays off, so a formula cannot hold links, pictures or its own styles.
      html = katex.renderToString(tex, { displayMode: display, strict: 'ignore', maxSize: 40 });
    } catch {
      html = null;
    }
    if (done.size >= KEPT) done.clear();
    done.set(key, html);
  }
  return html;
}
