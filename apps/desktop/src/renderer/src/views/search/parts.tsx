import { Check, Copy, FolderOpen, Minus, RotateCw, TriangleAlert } from 'lucide-react';
import type { ReactNode } from 'react';
import type { HubFailure } from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { notify, notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { openSettings } from '../settings/section';
import type { AbilityRow } from './abilities';
import type { OwnEntry } from './own';
import styles from './Search.module.css';

/** What the details of a result start from. */
export interface DetailProps<Item> {
  /** The repository, or the paper's arXiv number. */
  id: string;
  /** The entry on this computer it was opened from. */
  own: OwnEntry | null;
  /** What the results say of it, shown until the rest is read. */
  listed: Item | null;
}

/** A repository's name, with its owner less prominent. */
export function RepositoryName({ id }: { id: string }) {
  const slash = id.indexOf('/');
  if (slash < 0) return <>{id}</>;
  return (
    <>
      <span className={styles.owner}>{id.slice(0, slash + 1)}</span>
      {id.slice(slash + 1)}
    </>
  );
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  return (
    <IconButton
      label={label}
      onClick={() =>
        invoke('clipboard:write', text).then(() => notify(`Copied ${text}`), notifyError)
      }
    >
      <Copy size={14} strokeWidth={1.8} />
    </IconButton>
  );
}

export function RevealButton({ path }: { path: string }) {
  return (
    <IconButton
      label="Show in folder"
      onClick={() => invoke('shell:reveal', path).catch(notifyError)}
    >
      <FolderOpen size={15} strokeWidth={1.8} />
    </IconButton>
  );
}

/** Facts with their labels, in as many columns as fit. */
export function Facts({ rows }: { rows: readonly (readonly [string, ReactNode] | null)[] }) {
  const shown = rows.filter((row) => row !== null && row[1] !== null && row[1] !== '');
  if (!shown.length) return null;
  return (
    <dl className={styles.facts}>
      {shown.map((row) => (
        <div key={row![0]}>
          <dt>{row![0]}</dt>
          <dd>{row![1]}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Abilities({ rows }: { rows: readonly AbilityRow[] }) {
  return (
    <ul className={styles.abilities}>
      {rows.map(({ label, ability, text }) => (
        <li key={label} data-ability={ability}>
          {ability === 'yes' ? (
            <Check size={14} strokeWidth={2.2} aria-label="Works" />
          ) : ability === 'maybe' ? (
            <TriangleAlert size={14} strokeWidth={1.8} aria-label="May not work" />
          ) : (
            <Minus size={14} strokeWidth={2.2} aria-label="Does not work" />
          )}
          <strong>{label}</strong>
          <span>{text}</span>
        </li>
      ))}
    </ul>
  );
}

/** What went wrong with the Hub, and what can be done about it. */
export function Failure({ failure, onRetry }: { failure: HubFailure; onRetry(): void }) {
  return (
    <div className={styles.failure} role="alert">
      <p>{failure.message}.</p>
      <div>
        {failure.kind === 'locked' ? (
          <Button onClick={() => openSettings('Connections')}>Open Settings</Button>
        ) : null}
        {failure.kind === 'locked' || failure.kind === 'missing' ? null : (
          <Button onClick={onRetry}>
            <RotateCw size={13} strokeWidth={1.8} />
            Try again
          </Button>
        )}
      </div>
    </div>
  );
}

/**
 * Why something on the Hub needs the user's token. Its author gives access on its page,
 * whose address can be copied from here.
 */
export function NeedsAccess({ reason, address }: { reason: string; address: string }) {
  return (
    <div className={styles.failure}>
      <p>{reason}.</p>
      <div>
        <Button
          onClick={() =>
            invoke('clipboard:write', address).then(() => notify(`Copied ${address}`), notifyError)
          }
        >
          <Copy size={13} strokeWidth={1.8} />
          Copy address
        </Button>
        <Button onClick={() => openSettings('Connections')}>Open Settings</Button>
      </div>
    </div>
  );
}

/** Grey bars where text will be. */
export function Waiting({ lines, label }: { lines: number; label: string }) {
  return (
    <div className={styles.waiting} role="status" aria-label={label}>
      {Array.from({ length: lines }, (_, index) => (
        <span key={index} />
      ))}
    </div>
  );
}
