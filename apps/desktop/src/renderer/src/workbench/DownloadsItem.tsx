import { ArrowDownToLine, FolderOpen, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { Download } from '@shared/hub';
import { invoke } from '../lib/bridge';
import { formatBytes } from '../lib/format';
import { isActive, openDownload, progressOf, useDownloads } from '../state/downloads';
import { notifyError } from '../state/notifications';
import { Button } from '../ui/Button';
import { IconButton } from '../ui/IconButton';
import { tip } from '../ui/Tooltip';
import { DownloadProgress } from './DownloadProgress';
import styles from './DownloadsItem.module.css';

const leaveList = (download: Download) => invoke('hub:cancel', download.id).catch(notifyError);

function Entry({ download, onOpen }: { download: Download; onOpen(): void }) {
  const done = download.state === 'done';
  return (
    <li className={styles.entry}>
      <div className={styles.name}>
        <strong {...tip(download.title, { overflow: true, side: 'top' })}>{download.title}</strong>
        {done ? (
          <>
            <span>{formatBytes(download.bytes)}</span>
            <Button
              onClick={() => {
                openDownload(download);
                onOpen();
              }}
            >
              Open
            </Button>
            {download.path ? (
              <IconButton
                label="Show in folder"
                size="sm"
                onClick={() => invoke('shell:reveal', download.path!).catch(notifyError)}
              >
                <FolderOpen size={14} strokeWidth={1.8} />
              </IconButton>
            ) : null}
            <IconButton label="Remove from list" size="sm" onClick={() => leaveList(download)}>
              <X size={13} strokeWidth={2} />
            </IconButton>
          </>
        ) : null}
      </div>
      {done ? null : <DownloadProgress download={download} />}
    </li>
  );
}

/** The downloads and how far they are, with a list of them that opens over the status bar. */
export function DownloadsItem({ className }: { className: string | undefined }) {
  const items = useDownloads((state) => state.items);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    list.current?.focus();
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.stopPropagation();
      setOpen(false);
      root.current?.querySelector('button')?.focus();
    };
    window.addEventListener('pointerdown', onPointerDown, { capture: true });
    window.addEventListener('keydown', onKeyDown, { capture: true });
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, { capture: true });
      window.removeEventListener('keydown', onKeyDown, { capture: true });
    };
  }, [open]);

  if (!items.length) return null;
  const active = items.filter(isActive);
  const failed = items.filter(({ state }) => state === 'failed');
  const total = {
    bytes: active.reduce((sum, { bytes }) => sum + bytes, 0),
    received: active.reduce((sum, { received }) => sum + received, 0),
  };
  const label = active.length
    ? `Downloading ${active.length === 1 ? active[0]!.title : `${active.length} items`}, ${Math.floor(progressOf(total) * 100)}%`
    : failed.length
      ? 'Download stopped'
      : 'Downloads';
  return (
    <div ref={root} className={styles.root}>
      <button
        type="button"
        className={className}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen(!open)}
      >
        <ArrowDownToLine size={12} strokeWidth={2} aria-hidden />
        <span
          className={styles.label}
          data-failed={(!active.length && failed.length > 0) || undefined}
        >
          {label}
        </span>
      </button>
      {open ? (
        <div ref={list} className={styles.panel} role="dialog" aria-label="Downloads" tabIndex={-1}>
          <header>
            <h2>Downloads</h2>
            {items.some(({ state }) => state === 'done') ? (
              <button
                type="button"
                onClick={() => {
                  for (const item of items) if (item.state === 'done') void leaveList(item);
                }}
              >
                Clear finished
              </button>
            ) : null}
          </header>
          <ul>
            {[...items].reverse().map((download) => (
              <Entry key={download.id} download={download} onOpen={() => setOpen(false)} />
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
