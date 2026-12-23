import { useState } from 'react';
import type { HubKind } from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { formatBytes } from '../../lib/format';
import { refreshLibrary } from '../../state/library';
import { notify, notifyError } from '../../state/notifications';
import styles from './Search.module.css';
import { follow } from './store';

/** Links shown before "more". */
const FIRST_LINKS = 8;

/** Links that show something else here, such as the model another one was made from. */
export function Links({ ids, kind }: { ids: readonly string[]; kind: HubKind }) {
  const [all, setAll] = useState(false);
  // One more is not worth a button.
  const shown = all || ids.length <= FIRST_LINKS + 1 ? ids : ids.slice(0, FIRST_LINKS);
  return (
    <span className={styles.links}>
      {shown.map((id) => (
        <button key={id} type="button" onClick={() => follow({ kind, from: 'hub', id })}>
          {kind === 'papers' ? `arXiv ${id}` : id}
        </button>
      ))}
      {shown.length < ids.length ? (
        <button type="button" data-more onClick={() => setAll(true)}>
          {ids.length - shown.length} more
        </button>
      ) : null}
    </span>
  );
}

/** Asks before a downloaded model or dataset goes to the trash. */
export async function removeFromDisk(
  kind: 'model' | 'dataset',
  id: string,
  name: string,
  bytes: number | null,
): Promise<void> {
  const bin = window.trainloss.platform === 'win32' ? 'Recycle Bin' : 'Trash';
  try {
    const answer = await invoke('dialog:message', {
      message: `Remove ${name} from this computer?`,
      detail: `${bytes ? `${formatBytes(bytes)} go` : 'Its files go'} to the ${bin}.${
        kind === 'model' ? ' Other programs that use the Hugging Face cache lose it too.' : ''
      }`,
      buttons: ['Remove', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
    });
    if (answer !== 0) return;
    await invoke('hub:remove', kind, id);
    await refreshLibrary();
    notify(`Moved ${name} to the ${bin}`);
  } catch (error) {
    notifyError(error);
  }
}
