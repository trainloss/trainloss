import { ChevronRight } from 'lucide-react';
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { DEFAULT_ANTHROPIC_MODEL, type AgentItem } from '@shared/agent';
import { invoke } from '../../lib/bridge';
import { holdLinks } from '../../lib/links';
import { relativeTo } from '../../lib/paths';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useSettings } from '../../state/settings';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { renderMarkdown } from '../notebook/render';
import styles from './AgentView.module.css';
import { editLines, isWaiting, STATUS_LABELS, toolLabel } from './items';
import { approveCall, syncAgent, useAgent } from './store';

type ToolItem = Extract<AgentItem, { kind: 'tool' }>;

/** Scrolling stays at the bottom while the reader is there. */
const PIN_DISTANCE = 40;

const AssistantMessage = memo(function AssistantMessage({
  item,
}: {
  item: Extract<AgentItem, { kind: 'assistant' }>;
}) {
  const html = useMemo(() => (item.text ? renderMarkdown(item.text) : ''), [item.text]);
  return (
    <div className={styles.assistant}>
      {item.thinking ? (
        <details className={styles.thinking}>
          <summary>Thinking</summary>
          <p>{item.thinking}</p>
        </details>
      ) : null}
      {html ? (
        <div
          className={styles.markdown}
          onClick={holdLinks}
          // The HTML is sanitized by renderMarkdown.
          dangerouslySetInnerHTML={{ __html: html }}
        />
      ) : null}
    </div>
  );
});

function stringField(item: ToolItem, name: string): string | null {
  const value = item.input[name];
  return typeof value === 'string' ? value : null;
}

/** What a file change will do, shown before it is approved and after it ran. */
function ChangePreview({ item }: { item: ToolItem }) {
  if (item.name === 'write_file') {
    const content = stringField(item, 'content');
    return content === null ? null : <pre className={styles.code}>{content}</pre>;
  }
  if (item.name === 'edit_file') {
    const oldText = stringField(item, 'old_text');
    const newText = stringField(item, 'new_text');
    if (oldText === null || newText === null) return null;
    return (
      <pre className={styles.code}>
        {editLines(oldText, newText).map((line, index) => (
          <span key={index} className={styles.diffLine} data-kind={line.kind}>
            {line.kind === 'removed' ? '- ' : line.kind === 'added' ? '+ ' : '  '}
            {line.text}
          </span>
        ))}
      </pre>
    );
  }
  return null;
}

const ToolCall = memo(function ToolCall({ item }: { item: ToolItem }) {
  const head = (
    <>
      <span className={styles.toolName}>{toolLabel(item.name)}</span>
      <span className={styles.subject}>{item.subject}</span>
    </>
  );

  if (item.status === 'approval') {
    return (
      <div className={styles.tool} data-status="approval">
        <div className={styles.toolHead}>{head}</div>
        <ChangePreview item={item} />
        <div className={styles.approval}>
          <Button variant="primary" onClick={() => approveCall(item.id, true)}>
            Allow
          </Button>
          <Button onClick={() => approveCall(item.id, false)}>Deny</Button>
        </div>
      </div>
    );
  }

  return (
    <details className={styles.tool} data-status={item.status}>
      <summary className={styles.toolHead}>
        <ChevronRight size={12} strokeWidth={2} className={styles.chevron} aria-hidden />
        {head}
        {STATUS_LABELS[item.status] ? (
          <span className={styles.status}>{STATUS_LABELS[item.status]}</span>
        ) : null}
      </summary>
      <ChangePreview item={item} />
      {item.output ? <pre className={styles.output}>{item.output}</pre> : null}
    </details>
  );
});

function ErrorMessage({ item }: { item: Extract<AgentItem, { kind: 'error' }> }) {
  return (
    <div className={styles.error} role="alert">
      <p>{item.message}</p>
      {item.action === 'settings' ? (
        <Button onClick={() => useEditors.getState().open({ kind: 'settings' })}>
          Open settings
        </Button>
      ) : null}
    </div>
  );
}

function Item({ item }: { item: AgentItem }) {
  switch (item.kind) {
    case 'user':
      return <div className={styles.user}>{item.text}</div>;
    case 'assistant':
      return <AssistantMessage item={item} />;
    case 'tool':
      return <ToolCall item={item} />;
    case 'error':
      return <ErrorMessage item={item} />;
  }
}

/** The file in the active tab, relative to the open folder. */
function activeFile(): string | null {
  const { tabs, activeId } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === activeId);
  const root = useWorkspace.getState().workspace?.root;
  if (tab?.input.kind !== 'file' || !root) return null;
  return relativeTo(root, tab.input.path);
}

function Composer({ running, onSend }: { running: boolean; onSend(): void }) {
  const [text, setText] = useState('');
  const input = useRef<HTMLTextAreaElement>(null);
  const provider = useSettings((state) => state.values['agent.provider']);
  const modelSetting = useSettings((state) => state.values['agent.model']);
  const model = modelSetting.trim() || (provider === 'anthropic' ? DEFAULT_ANTHROPIC_MODEL : '');

  useEffect(() => input.current?.focus(), []);

  const send = () => {
    const message = text.trim();
    if (!message || running) return;
    setText('');
    onSend();
    invoke('agent:send', message, { activeFile: activeFile() }).catch(notifyError);
  };

  return (
    <form
      className={styles.composer}
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      <label htmlFor="agent-message" className={styles.label}>
        Message
      </label>
      <textarea
        id="agent-message"
        ref={input}
        className={styles.input}
        value={text}
        rows={3}
        spellCheck
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            send();
          }
        }}
      />
      <div className={styles.bar}>
        <span className={styles.model}>{model}</span>
        {running ? (
          <Button onClick={() => invoke('agent:stop').catch(notifyError)}>Stop</Button>
        ) : (
          <Button type="submit" variant="primary" disabled={!text.trim()}>
            Send
          </Button>
        )}
      </div>
    </form>
  );
}

export function AgentView() {
  const items = useAgent((state) => state.items);
  const running = useAgent((state) => state.running);
  const log = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  useEffect(() => syncAgent(), []);

  useLayoutEffect(() => {
    const element = log.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [items, running]);

  return (
    <>
      <div
        ref={log}
        className={styles.log}
        onScroll={(event) => {
          const element = event.currentTarget;
          pinned.current =
            element.scrollHeight - element.scrollTop - element.clientHeight < PIN_DISTANCE;
        }}
      >
        {items.length === 0 && !running ? (
          <EmptyState message="No conversation" />
        ) : (
          items.map((item) => <Item key={item.id} item={item} />)
        )}
        {isWaiting(items, running) ? <p className={styles.working}>Working</p> : null}
      </div>
      <Composer
        running={running}
        onSend={() => {
          pinned.current = true;
        }}
      />
    </>
  );
}
