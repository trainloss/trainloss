import { RotateCw, X } from 'lucide-react';
import type { Download } from '@shared/hub';
import { invoke } from '../lib/bridge';
import { formatBytes } from '../lib/format';
import { progressOf, timeLeft } from '../state/downloads';
import { notifyError } from '../state/notifications';
import { Button } from '../ui/Button';
import { IconButton } from '../ui/IconButton';
import styles from './DownloadProgress.module.css';

/** A download that is going on or failed, with what can be done with it. */
export function DownloadProgress({ download }: { download: Download }) {
  const { id, state, bytes, received, rate, error } = download;
  const cancel = () => invoke('hub:cancel', id).catch(notifyError);
  if (state === 'failed') {
    return (
      <div className={styles.failed}>
        <p role="alert">{error}.</p>
        <Button onClick={() => invoke('hub:retry', id).catch(notifyError)}>
          <RotateCw size={13} strokeWidth={1.8} />
          Try again
        </Button>
        <Button onClick={cancel}>Remove</Button>
      </div>
    );
  }
  const part = progressOf(download);
  const amount = bytes
    ? `${formatBytes(received)} of ${formatBytes(bytes)}`
    : state === 'waiting'
      ? 'Waiting for the other downloads'
      : 'Starting';
  return (
    <div className={styles.progress}>
      <div
        className={styles.track}
        role="progressbar"
        aria-label={`Downloading ${download.title}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(part * 100)}
      >
        <span style={{ width: `${part * 100}%` }} />
      </div>
      <IconButton label="Cancel download" size="sm" onClick={cancel}>
        <X size={13} strokeWidth={2} />
      </IconButton>
      <p>
        {amount}
        <span>
          {[rate > 0 ? `${formatBytes(rate)}/s` : null, timeLeft(download)]
            .filter(Boolean)
            .join(', ')}
        </span>
      </p>
    </div>
  );
}
