import { memo, useMemo, type CSSProperties } from 'react';
import { parseAnsi, type AnsiSpan } from './ansi';
import type { DataOutput, JsonObject, Output } from './nbformat';
import styles from './NotebookEditor.module.css';
import {
  IMAGE_TYPES,
  isEmptyHtml,
  pickMime,
  renderLatex,
  renderMarkdown,
  sanitizeHtml,
} from './render';
import { RichHtml } from './RichHtml';

function spanStyle(span: AnsiSpan): CSSProperties | undefined {
  if (Object.keys(span).length === 1) return undefined;
  return {
    color: span.color,
    backgroundColor: span.background,
    fontWeight: span.bold ? 600 : undefined,
    opacity: span.dim ? 0.7 : undefined,
    fontStyle: span.italic ? 'italic' : undefined,
    textDecoration: span.underline ? 'underline' : undefined,
  };
}

function AnsiText({ text, className }: { text: string; className?: string }) {
  // A carriage return left at the end of a line waits for text that replaces the line.
  const spans = useMemo(() => parseAnsi(text.replace(/\r/g, '')), [text]);
  return (
    <pre className={className}>
      {spans.map((span, index) => {
        const style = spanStyle(span);
        return style ? (
          <span key={index} style={style}>
            {span.text}
          </span>
        ) : (
          span.text
        );
      })}
    </pre>
  );
}

function imageSize(metadata: JsonObject, mime: string): { width?: number; height?: number } {
  const entry = metadata[mime];
  if (!entry || typeof entry !== 'object') return {};
  const { width, height } = entry as { width?: unknown; height?: unknown };
  return {
    ...(typeof width === 'number' ? { width } : {}),
    ...(typeof height === 'number' ? { height } : {}),
  };
}

function RichOutput({ output, folder }: { output: DataOutput; folder: string }) {
  const shown = useMemo(() => {
    const html =
      typeof output.data['text/html'] === 'string' ? sanitizeHtml(output.data['text/html']) : null;
    const skip = new Set<string>(html !== null && isEmptyHtml(html) ? ['text/html'] : []);
    return { html, mime: pickMime(output.data, skip) };
  }, [output.data]);
  const { mime, html } = shown;
  const value = mime ? output.data[mime] : null;
  const plain = typeof output.data['text/plain'] === 'string' ? output.data['text/plain'] : '';

  if (mime === 'text/html' && html !== null) {
    return <RichHtml html={html} folder={folder} className={styles.html} />;
  }
  if (mime && IMAGE_TYPES.has(mime) && typeof value === 'string') {
    return (
      <img
        className={styles.image}
        src={`data:${mime};base64,${value.replace(/\s/g, '')}`}
        alt={plain}
        {...imageSize(output.metadata, mime)}
      />
    );
  }
  if (mime === 'image/svg+xml' && typeof value === 'string') {
    // As an image, an SVG cannot run scripts or reach the page.
    return (
      <img
        className={styles.image}
        src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(value)}`}
        alt={plain}
        {...imageSize(output.metadata, mime)}
      />
    );
  }
  if (mime === 'text/markdown' && typeof value === 'string') {
    return <RichHtml html={renderMarkdown(value)} folder={folder} className={styles.markdown} />;
  }
  if (mime === 'text/latex' && typeof value === 'string') {
    return <RichHtml html={renderLatex(value)} folder={folder} className={styles.markdown} />;
  }
  if (mime === 'application/json') {
    return <pre className={styles.text}>{JSON.stringify(value, null, 2)}</pre>;
  }
  if (typeof value === 'string') return <AnsiText text={value} className={styles.text} />;
  return null;
}

function OutputView({ output, folder }: { output: Output; folder: string }) {
  switch (output.output_type) {
    case 'stream':
      return (
        <AnsiText
          text={output.text}
          className={output.name === 'stderr' ? styles.stderr : styles.text}
        />
      );
    case 'error':
      return <AnsiText text={output.traceback.join('\n')} className={styles.error} />;
    default:
      return <RichOutput output={output} folder={folder} />;
  }
}

export const Outputs = memo(function Outputs({
  outputs,
  folder,
}: {
  outputs: Output[];
  /** Where pictures that outputs name by file are looked for. */
  folder: string;
}) {
  return (
    <div className={styles.outputs}>
      {outputs.map((output, index) => (
        <OutputView key={index} output={output} folder={folder} />
      ))}
    </div>
  );
});
