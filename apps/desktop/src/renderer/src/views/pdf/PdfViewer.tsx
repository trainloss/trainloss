import {
  FolderOpen,
  Maximize2,
  MessageSquarePlus,
  MoveHorizontal,
  PanelLeft,
  RotateCcw,
  RotateCw,
  Search,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { PdfSource } from '@shared/papers';
import { formatBinding } from '../../commands/keybindings';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { useTabRef, useTabState } from '../../state/tab-memory';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import styles from './PdfViewer.module.css';
import './text-layer.css';
import type { PDFDocumentProxy } from './pdfjs';
import { CSS_UNITS, fitPercent, nextZoom, type PageSize, type Zoom } from './zoom';
import { tip } from '../../ui/Tooltip';
import { referencePdf } from '../agent/store';
import { FindBar } from './FindBar';
import { placeAt, showPlace, type Place } from './place';
import { readPdf } from './read';
import { usePdfFind } from './usePdfFind';

/** The width of a page thumbnail, in pixels. */
const THUMB_WIDTH = 108;
/** How far down the view the page counts as the one shown, as a share of its height. */
const READING_LINE = 0.35;

/**
 * A PDF in the editor area: pages drawn as they scroll into view, with their text laid
 * over them so it can be selected, copied and searched, page thumbnails down the side,
 * zoom from 100% or to fit the page or the width, and rotation. It reloads when the file
 * changes on disk.
 */
export function PdfViewer({ source, title }: { source: PdfSource; title: string }) {
  const path = source.kind === 'file' ? source.path : null;
  const [document, setDocument] = useState<PDFDocumentProxy | null>(null);
  const [sizes, setSizes] = useState<PageSize[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useTabState<Zoom>('zoom', 100);
  const [rotation, setRotation] = useTabState('rotation', 0);
  const [current, setCurrent] = useState(1);
  const [pageText, setPageText] = useState('1');
  const [thumbnails, setThumbnails] = useTabState('thumbnails', true);
  const [box, setBox] = useState({ width: 0, height: 0 });
  const [version, setVersion] = useState(0);
  const scroller = useRef<HTMLDivElement>(null);
  /** What the view shows, to come back to when the pages change size. */
  const placeRef = useTabRef<Place | null>('place', null);
  /** Changes with each loaded document, so drawn canvases from the last one are redrawn. */
  const [generation, setGeneration] = useState(0);

  // Load the file, and again whenever it changes on disk.
  useEffect(() => {
    let cancelled = false;
    let task: { destroy(): Promise<void> } | null = null;
    void (async () => {
      try {
        const [bytes, pdfjs] = await Promise.all([readPdf(source), import('./pdfjs')]);
        // pdf.js takes ownership of the buffer it reads.
        const loading = pdfjs.getDocument({ data: bytes.slice(), ...pdfjs.pdfOptions() });
        task = loading;
        const loaded = await loading.promise;
        const measured: PageSize[] = [];
        for (let number = 1; number <= loaded.numPages; number += 1) {
          const page = await loaded.getPage(number);
          const viewport = page.getViewport({ scale: 1 });
          measured.push({ width: viewport.width, height: viewport.height });
        }
        if (cancelled) return;
        setGeneration((value) => value + 1);
        setDocument(loaded);
        setSizes(measured);
        setError(null);
      } catch (reason) {
        if (!cancelled) setError(errorMessage(reason));
      }
    })();
    return () => {
      cancelled = true;
      if (task) void task.destroy();
    };
    // A tab keeps its source; a file reloads when it changes on disk.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, version]);

  useEffect(
    () =>
      subscribe('fs:changed', ({ paths }) => {
        if (path && paths.includes(path)) setVersion((value) => value + 1);
      }),
    [path],
  );

  // The view's size, for fitting pages to it.
  useLayoutEffect(() => {
    const element = scroller.current;
    if (!element) return;
    const observer = new ResizeObserver(() =>
      setBox({ width: element.clientWidth, height: element.clientHeight }),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [document]);

  const reference = sizes[Math.max(0, current - 1)] ?? sizes[0];
  const percent = useMemo(() => {
    if (typeof zoom === 'number') return zoom;
    if (!reference || !box.width) return 100;
    return fitPercent(reference, box, zoom, rotation);
  }, [zoom, reference, box, rotation]);
  const scale = (percent / 100) * CSS_UNITS;
  const find = usePdfFind({ document, scroller, page: current, scale, rotation });
  const { onText } = find;

  const pageBox = useCallback(
    (size: PageSize) => {
      const turned = rotation % 180 !== 0;
      return {
        width: Math.floor((turned ? size.height : size.width) * scale),
        height: Math.floor((turned ? size.width : size.height) * scale),
      };
    },
    [rotation, scale],
  );

  // Zooming, turning or reloading the pages leaves the same part of them in view.
  useLayoutEffect(() => {
    const root = scroller.current;
    if (root && placeRef.current) showPlace(root, placeRef.current);
  }, [placeRef, sizes, scale, rotation]);

  // Draw pages near the view; drop the rest so long documents stay light.
  useEffect(() => {
    const root = scroller.current;
    if (!root || !document) return;
    const tasks = new Map<HTMLCanvasElement, { cancel(): void }>();
    const texts = new Map<HTMLCanvasElement, { cancel(): void }>();
    const draw = async (canvas: HTMLCanvasElement) => {
      const number = Number(canvas.dataset['page']);
      const want = `${generation}:${percent}:${rotation}`;
      if (canvas.dataset['drawn'] === want || canvas.dataset['drawing'] === want) return;
      canvas.dataset['drawing'] = want;
      try {
        const page = await document.getPage(number);
        const ratio = window.devicePixelRatio || 1;
        const viewport = page.getViewport({ scale: scale * ratio, rotation });
        const offscreen = window.document.createElement('canvas');
        offscreen.width = Math.ceil(viewport.width);
        offscreen.height = Math.ceil(viewport.height);
        const context = offscreen.getContext('2d');
        if (!context) return;
        const task = page.render({ canvas: offscreen, canvasContext: context, viewport });
        tasks.set(canvas, task);
        await task.promise;
        if (canvas.dataset['drawing'] !== want) return;
        canvas.width = offscreen.width;
        canvas.height = offscreen.height;
        canvas.getContext('2d')?.drawImage(offscreen, 0, 0);
        // The page's text over it, invisible, where the page draws each run of it.
        const layer = canvas.parentElement?.querySelector<HTMLDivElement>('[data-text]');
        if (layer) {
          const { TextLayer } = await import('./pdfjs');
          const textViewport = page.getViewport({ scale, rotation });
          layer.replaceChildren();
          layer.style.setProperty(
            '--total-scale-factor',
            String(textViewport.scale * textViewport.userUnit),
          );
          const text = new TextLayer({
            textContentSource: page.streamTextContent({ includeMarkedContent: true }),
            container: layer,
            viewport: textViewport,
          });
          texts.set(canvas, text);
          await text.render();
          onText(number, text.textDivs);
        }
        canvas.dataset['drawn'] = want;
      } catch {
        // Cancelled by a newer zoom or by scrolling away.
      } finally {
        tasks.delete(canvas);
        texts.delete(canvas);
        if (canvas.dataset['drawing'] === want) delete canvas.dataset['drawing'];
      }
    };
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const canvas = entry.target as HTMLCanvasElement;
          if (entry.isIntersecting) void draw(canvas);
          else {
            tasks.get(canvas)?.cancel();
            texts.get(canvas)?.cancel();
            delete canvas.dataset['drawing'];
          }
        }
      },
      { root, rootMargin: '360px 0px' },
    );
    root.querySelectorAll<HTMLCanvasElement>('canvas[data-page]').forEach((canvas) => {
      observer.observe(canvas);
    });
    return () => {
      observer.disconnect();
      for (const task of tasks.values()) task.cancel();
      for (const text of texts.values()) text.cancel();
    };
  }, [document, generation, percent, rotation, scale, onText]);

  const onScroll = () => {
    const root = scroller.current;
    if (!root) return;
    const place = placeAt(root, root.clientWidth / 2, root.clientHeight * READING_LINE);
    placeRef.current = place;
    if (place && place.page !== current) {
      setCurrent(place.page);
      setPageText(String(place.page));
    }
  };

  const goToPage = (number: number) => {
    const target = Math.max(1, Math.min(sizes.length, number));
    scroller.current
      ?.querySelector(`[data-host="${target}"]`)
      ?.scrollIntoView({ block: 'start', behavior: 'auto' });
    setCurrent(target);
    setPageText(String(target));
  };

  const zoomBy = (direction: 1 | -1) => setZoom(nextZoom(percent, direction));

  // Ctrl with the wheel zooms, keeping the page under the pointer in place.
  useEffect(() => {
    const root = scroller.current;
    if (!root) return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const view = root.getBoundingClientRect();
      placeRef.current = placeAt(root, event.clientX - view.left, event.clientY - view.top);
      setZoom((value) => {
        const from =
          typeof value === 'number'
            ? value
            : reference && box.width
              ? fitPercent(reference, box, value, rotation)
              : 100;
        return nextZoom(from, event.deltaY < 0 ? 1 : -1);
      });
    };
    root.addEventListener('wheel', onWheel, { passive: false });
    return () => root.removeEventListener('wheel', onWheel);
  }, [reference, box, rotation, document, placeRef, setZoom]);

  if (error) return <EmptyState message={`${title} could not be opened: ${error}`} />;
  if (!document) {
    return (
      <EmptyState message={source.kind === 'paper' ? 'Opening the paper' : 'Opening the PDF'} />
    );
  }

  const fitted = zoom === 'fit-page' || zoom === 'fit-width';

  return (
    <div className={styles.viewer}>
      <div className={styles.bar} role="toolbar" aria-label="PDF">
        <div className={styles.left}>
          <IconButton
            label="Page thumbnails"
            size="sm"
            active={thumbnails}
            aria-pressed={thumbnails}
            onClick={() => setThumbnails((value) => !value)}
          >
            <PanelLeft size={15} strokeWidth={1.8} />
          </IconButton>
          <span className={styles.title} {...tip(title, { overflow: true })}>
            {title}
          </span>
        </div>
        <div className={styles.center}>
          <input
            className={styles.pageInput}
            value={pageText}
            aria-label="Page"
            inputMode="numeric"
            onChange={(event) => setPageText(event.target.value.replace(/[^0-9]/g, ''))}
            onKeyDown={(event) => {
              if (event.key === 'Enter') goToPage(Number(pageText) || current);
            }}
            onBlur={() => setPageText(String(current))}
          />
          <span className={styles.count}>/ {sizes.length}</span>
          <span className={styles.separator} aria-hidden="true" />
          <IconButton label="Zoom out" keys="Ctrl+Wheel" size="sm" onClick={() => zoomBy(-1)}>
            <ZoomOut size={15} strokeWidth={1.8} />
          </IconButton>
          <span className={styles.percent} aria-live="polite">
            {percent}%
          </span>
          <IconButton label="Zoom in" keys="Ctrl+Wheel" size="sm" onClick={() => zoomBy(1)}>
            <ZoomIn size={15} strokeWidth={1.8} />
          </IconButton>
        </div>
        <div className={styles.right}>
          <IconButton
            label={zoom === 'fit-width' ? 'Fit page' : 'Fit width'}
            size="sm"
            active={fitted}
            onClick={() => setZoom(zoom === 'fit-width' ? 'fit-page' : 'fit-width')}
          >
            {zoom === 'fit-width' ? (
              <Maximize2 size={15} strokeWidth={1.8} />
            ) : (
              <MoveHorizontal size={15} strokeWidth={1.8} />
            )}
          </IconButton>
          <IconButton
            label="Find"
            keys={formatBinding('Mod+F')}
            size="sm"
            active={find.open}
            onClick={find.show}
          >
            <Search size={15} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label="Rotate left"
            size="sm"
            onClick={() => setRotation((value) => (value + 270) % 360)}
          >
            <RotateCcw size={15} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label="Rotate right"
            size="sm"
            onClick={() => setRotation((value) => (value + 90) % 360)}
          >
            <RotateCw size={15} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Ask the agent" size="sm" onClick={() => referencePdf(source, title)}>
            <MessageSquarePlus size={15} strokeWidth={1.8} />
          </IconButton>
          {path ? (
            <IconButton
              label="Show in folder"
              size="sm"
              onClick={() => invoke('shell:reveal', path).catch(notifyError)}
            >
              <FolderOpen size={15} strokeWidth={1.8} />
            </IconButton>
          ) : null}
        </div>
      </div>
      <div className={styles.body}>
        {thumbnails ? (
          <Thumbnails
            document={document}
            sizes={sizes}
            current={current}
            rotation={rotation}
            generation={generation}
            onPage={goToPage}
          />
        ) : null}
        <div ref={scroller} className={styles.scroll} tabIndex={-1} onScroll={onScroll}>
          {sizes.map((size, index) => {
            const { width, height } = pageBox(size);
            return (
              <div
                key={index}
                className={styles.page}
                data-host={index + 1}
                style={{ width, height }}
              >
                <canvas
                  data-page={index + 1}
                  aria-label={`Page ${index + 1}`}
                  style={{ width, height }}
                />
                <div className="pdf-text-layer" data-text={index + 1} />
              </div>
            );
          })}
        </div>
      </div>
      {find.open ? (
        <FindBar
          find={find}
          onClose={() => {
            find.close();
            scroller.current?.focus();
          }}
        />
      ) : null}
    </div>
  );
}

/** Small pages down the side, drawn as they come into view; clicking one goes there. */
function Thumbnails({
  document,
  sizes,
  current,
  rotation,
  generation,
  onPage,
}: {
  document: PDFDocumentProxy;
  sizes: PageSize[];
  current: number;
  rotation: number;
  generation: number;
  onPage(page: number): void;
}) {
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = list.current;
    if (!root) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const canvas = entry.target as HTMLCanvasElement;
          const want = `${generation}:${rotation}`;
          if (canvas.dataset['drawn'] === want) continue;
          canvas.dataset['drawn'] = want;
          const number = Number(canvas.dataset['thumb']);
          void (async () => {
            try {
              const page = await document.getPage(number);
              const base = page.getViewport({ scale: 1, rotation });
              const ratio = window.devicePixelRatio || 1;
              const viewport = page.getViewport({
                scale: (THUMB_WIDTH / base.width) * ratio,
                rotation,
              });
              canvas.width = Math.ceil(viewport.width);
              canvas.height = Math.ceil(viewport.height);
              const context = canvas.getContext('2d');
              if (context) await page.render({ canvas, canvasContext: context, viewport }).promise;
            } catch {
              delete canvas.dataset['drawn'];
            }
          })();
        }
      },
      { root, rootMargin: '200px 0px' },
    );
    root.querySelectorAll('canvas[data-thumb]').forEach((canvas) => observer.observe(canvas));
    return () => observer.disconnect();
  }, [document, rotation, generation]);

  useEffect(() => {
    list.current
      ?.querySelector(`[data-thumb-host="${current}"]`)
      ?.scrollIntoView({ block: 'nearest' });
  }, [current]);

  return (
    <div ref={list} className={styles.side} aria-label="Pages">
      {sizes.map((size, index) => {
        const turned = rotation % 180 !== 0;
        const height = Math.round(
          (THUMB_WIDTH * (turned ? size.width : size.height)) / (turned ? size.height : size.width),
        );
        return (
          <button
            key={index}
            type="button"
            className={styles.thumb}
            data-thumb-host={index + 1}
            aria-current={index + 1 === current ? 'page' : undefined}
            aria-label={`Page ${index + 1}`}
            onClick={() => onPage(index + 1)}
          >
            <canvas data-thumb={index + 1} style={{ width: THUMB_WIDTH, height }} />
            <span>{index + 1}</span>
          </button>
        );
      })}
    </div>
  );
}
