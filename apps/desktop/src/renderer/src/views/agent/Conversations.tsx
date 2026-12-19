import { ArrowLeft, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { ConversationSummary } from '@shared/agent';
import { connectionTitle } from '@shared/connections';
import { invoke } from '../../lib/bridge';
import { connectionById, useConnections } from '../../state/connections';
import { notifyError } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import { compactAge } from '../git/diff';
import styles from './AgentView.module.css';
import { percentOf } from './picker';
import {
  listConversations,
  openConversation,
  removeConversation,
  showConversations,
  useAgent,
} from './store';

function describe(entry: ConversationSummary): string {
  const connection = entry.connectionId ? connectionById(entry.connectionId) : null;
  const parts = [
    compactAge(entry.updatedAt),
    `${entry.turns} ${entry.turns === 1 ? 'message' : 'messages'}`,
    connection ? connectionTitle(connection) : null,
  ];
  const percent = percentOf(entry.context);
  if (percent !== null) parts.push(`${percent}% of context`);
  return parts.filter(Boolean).join(' · ');
}

/** The project's conversations, newest first; one opens to carry on with it. */
export function Conversations() {
  const [list, setList] = useState<ConversationSummary[] | null>(null);
  const current = useAgent((state) => state.conversation?.id ?? null);
  const running = useAgent((state) => state.running);
  const folder = useWorkspace((state) => state.workspace?.name ?? null);
  // Connection names in the rows follow renames.
  useConnections((state) => state.state);

  const refresh = () => {
    listConversations().then(setList).catch(notifyError);
  };
  useEffect(refresh, [current]);

  const remove = async (entry: ConversationSummary) => {
    const answer = await invoke('dialog:message', {
      message: `Remove “${entry.title}”?`,
      detail: 'Its messages are deleted from TrainLoss. Files the agent changed stay as they are.',
      buttons: ['Remove', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
    }).catch(notifyError);
    if (answer !== 0) return;
    await removeConversation(entry.id).catch(notifyError);
    refresh();
  };

  return (
    <div className={styles.history}>
      <div className={styles.historyHead}>
        <IconButton
          label="Back to the conversation"
          size="sm"
          onClick={() => showConversations(false)}
        >
          <ArrowLeft size={14} strokeWidth={1.8} />
        </IconButton>
        <span className={styles.historyTitle}>
          Conversations{folder ? <span className={styles.historyFolder}> in {folder}</span> : null}
        </span>
      </div>
      {list === null ? null : list.length === 0 ? (
        <EmptyState message="No conversations in this project yet" />
      ) : (
        <ul className={styles.historyList}>
          {list.map((entry) => (
            <li
              key={entry.id}
              className={styles.historyRow}
              aria-current={entry.id === current || undefined}
            >
              <button
                type="button"
                className={styles.historyOpen}
                disabled={running && entry.id !== current}
                onClick={() =>
                  entry.id === current ? showConversations(false) : openConversation(entry.id)
                }
              >
                <span className={styles.historyName}>{entry.title}</span>
                <span className={styles.historyMeta}>
                  {entry.id === current
                    ? 'Open · '
                    : list.some((other) => other.previousId === entry.id)
                      ? 'Handed off · '
                      : ''}
                  {describe(entry)}
                </span>
              </button>
              <IconButton
                label="Remove conversation"
                size="sm"
                className={styles.historyRemove}
                disabled={entry.id === current && running}
                onClick={() => void remove(entry)}
              >
                <Trash2 size={13} strokeWidth={1.8} />
              </IconButton>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
