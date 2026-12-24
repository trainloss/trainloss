import { ChevronDown, ChevronRight, FileText, Paperclip, X } from 'lucide-react';
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  CONTEXT_CHOICES,
  contextLine,
  SLASH_COMMANDS,
  type AgentItem,
  type ContextSize,
} from '@shared/agent';
import { connectionTitle } from '@shared/connections';
import { MENU_SEPARATOR } from '@shared/ipc';
import { invoke } from '../../lib/bridge';
import { relativeTo } from '../../lib/paths';
import {
  checkConnections,
  connectionById,
  loadModels,
  useConnections,
} from '../../state/connections';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useSettings } from '../../state/settings';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import { renderMarkdown } from '../notebook/render';
import { RichHtml } from '../notebook/RichHtml';
import { openSettings } from '../settings/section';
import styles from './AgentView.module.css';
import { Conversations } from './Conversations';
import { editLines, isWaiting, STATUS_LABELS, toolLabel } from './items';
import {
  limitFor,
  meterTitle,
  modelName,
  notReady,
  percentOf,
  pickerMenu,
  readPick,
} from './picker';
import { paperChoices, paperMenu } from './references';
import {
  approveCall,
  chooseForContext,
  dropReference,
  handOff,
  newConversation,
  referenceKey,
  referencePdf,
  sendMessage,
  setChoice,
  stopAgent,
  syncAgent,
  useAgent,
  useAgentDraft,
  useAgentPage,
} from './store';
import { tip } from '../../ui/Tooltip';

type ToolItem = Extract<AgentItem, { kind: 'tool' }>;

/** Scrolling stays at the bottom while the reader is there. */
const PIN_DISTANCE = 40;

const AssistantMessage = memo(function AssistantMessage({
  item,
}: {
  item: Extract<AgentItem, { kind: 'assistant' }>;
}) {
  const html = useMemo(() => (item.text ? renderMarkdown(item.text) : ''), [item.text]);
  const folder = useWorkspace((state) => state.workspace?.root ?? null);
  return (
    <div className={styles.assistant}>
      {item.thinking ? (
        <details className={styles.thinking}>
          <summary>Thinking</summary>
          <p>{item.thinking}</p>
        </details>
      ) : null}
      {html ? <RichHtml html={html} folder={folder} className={styles.markdown} /> : null}
    </div>
  );
});

function stringField(item: ToolItem, ...names: string[]): string | null {
  for (const name of names) {
    const value = item.input[name];
    if (typeof value === 'string') return value;
  }
  return null;
}

function Diff({ oldText, newText }: { oldText: string; newText: string }) {
  return (
    <>
      {editLines(oldText, newText).map((line, index) => (
        <span key={index} className={styles.diffLine} data-kind={line.kind}>
          {line.kind === 'removed' ? '- ' : line.kind === 'added' ? '+ ' : '  '}
          {line.text}
        </span>
      ))}
    </>
  );
}

/** A unified diff as Codex reports it, coloured by line. */
function Patch({ text }: { text: string }) {
  return (
    <>
      {text.split('\n').map((line, index) => (
        <span
          key={index}
          className={styles.diffLine}
          data-kind={
            line.startsWith('+') && !line.startsWith('+++')
              ? 'added'
              : line.startsWith('-') && !line.startsWith('---')
                ? 'removed'
                : 'same'
          }
        >
          {line}
        </span>
      ))}
    </>
  );
}

/** What a call will do, shown before it is approved and after it ran. */
function ChangePreview({ item }: { item: ToolItem }) {
  const content = stringField(item, 'content');
  if ((item.name === 'write_file' || item.name === 'Write') && content !== null) {
    return <pre className={styles.code}>{content}</pre>;
  }
  if (item.name === 'edit_file' || item.name === 'Edit') {
    const oldText = stringField(item, 'old_text', 'old_string');
    const newText = stringField(item, 'new_text', 'new_string');
    if (oldText !== null && newText !== null) {
      return (
        <pre className={styles.code}>
          <Diff oldText={oldText} newText={newText} />
        </pre>
      );
    }
  }
  if (item.name === 'MultiEdit' && Array.isArray(item.input['edits'])) {
    const edits = item.input['edits'] as { old_string?: unknown; new_string?: unknown }[];
    return (
      <pre className={styles.code}>
        {edits.map((edit, index) => (
          <Diff
            key={index}
            oldText={String(edit.old_string ?? '')}
            newText={String(edit.new_string ?? '')}
          />
        ))}
      </pre>
    );
  }
  if (Array.isArray(item.input['changes'])) {
    const changes = item.input['changes'] as { path?: unknown; diff?: unknown }[];
    return (
      <pre className={styles.code}>
        {changes.map((change, index) => (
          <span key={index}>
            <span className={styles.diffPath}>{String(change.path ?? '')}</span>
            {typeof change.diff === 'string' ? <Patch text={change.diff} /> : null}
          </span>
        ))}
      </pre>
    );
  }
  const command = stringField(item, 'command');
  if (command !== null && command.includes('\n'))
    return <pre className={styles.code}>{command}</pre>;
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
        <Button onClick={() => openSettings('Connections')}>Open connections</Button>
      ) : null}
    </div>
  );
}

/** A bar of how full the context is. */
function Meter({ size, limit }: { size: ContextSize | null; limit?: number | null }) {
  const percent = percentOf(size);
  return (
    <span
      className={styles.meter}
      data-over={percent !== null && limit != null && percent >= limit ? '' : undefined}
      aria-hidden
    >
      <span style={{ width: `${percent ?? 0}%` }} />
    </span>
  );
}

function Notice({ item }: { item: Extract<AgentItem, { kind: 'notice' }> }) {
  const percent = item.context ? percentOf(item.context) : null;
  return (
    <div className={styles.notice} role="status">
      {item.context ? <Meter size={item.context} /> : null}
      <span className={styles.noticeText}>
        {item.text}
        {percent !== null && !item.text.startsWith('Context:') ? ` · ${percent}% used` : ''}
      </span>
      {item.picked ? <span className={styles.pill}>{item.picked}</span> : null}
    </div>
  );
}

function Item({ item }: { item: AgentItem }) {
  switch (item.kind) {
    case 'user':
      return (
        <div className={styles.user}>
          {item.text}
          {item.papers?.length ? (
            <ul className={styles.userPapers} aria-label="Papers sent with this message">
              {item.papers.map((title) => (
                <li key={title}>
                  <FileText size={12} strokeWidth={1.8} aria-hidden />
                  <span>{title}</span>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      );
    case 'assistant':
      return <AssistantMessage item={item} />;
    case 'tool':
      return <ToolCall item={item} />;
    case 'error':
      return <ErrorMessage item={item} />;
    case 'notice':
      return <Notice item={item} />;
  }
}

/** The conversation before this one, when it gave way while the panel was open. */
function Earlier({ title, items }: { title: string; items: AgentItem[] }) {
  const messages = items.filter((item) => item.kind === 'user').length;
  return (
    <details className={styles.earlier}>
      <summary>
        <ChevronRight size={12} strokeWidth={2} className={styles.chevron} aria-hidden />
        <span className={styles.earlierTitle}>{title}</span>
        <span className={styles.earlierMeta}>
          {messages} {messages === 1 ? 'message' : 'messages'}
        </span>
      </summary>
      <div className={styles.earlierItems}>
        {items.map((item) => (
          <Item key={item.id} item={item} />
        ))}
      </div>
    </details>
  );
}

/**
 * What the conversation started from: the handoff of the one before it, and that
 * conversation's messages when it gave way while the panel was open.
 */
function Continued({
  title,
  text,
  earlier,
}: {
  title: string | null;
  text: string;
  earlier: AgentItem[] | null;
}) {
  return (
    <details className={styles.continued}>
      <summary>
        <ChevronRight size={12} strokeWidth={2} className={styles.chevron} aria-hidden />
        <span>
          Continued from <strong>{title ?? 'an earlier conversation'}</strong>
        </span>
      </summary>
      <p className={styles.continuedText}>{text}</p>
      {earlier ? <Earlier title="Its messages" items={earlier} /> : null}
    </details>
  );
}

/** A message held at the Ask threshold, with what can happen to it. */
function LimitCard({ text, size }: { text: string; size: ContextSize }) {
  const askPercent = useSettings((state) => state.values['agent.askThreshold']);
  return (
    <>
      <div className={styles.user} data-waiting="">
        {text}
      </div>
      <section className={styles.limit} aria-label="Context limit reached">
        <div className={styles.limitHead}>
          <Meter size={size} limit={askPercent} />
          <strong>Context limit reached</strong>
        </div>
        <p className={styles.limitText}>
          This conversation uses {contextLine(size)}, past the {askPercent}% you set. Choose what
          happens before your message is sent.
        </p>
        <div className={styles.choices}>
          {CONTEXT_CHOICES.map((choice) => (
            <Button
              key={choice.id}
              variant={choice.id === 'handoff' ? 'primary' : 'secondary'}
              className={styles.choice}
              onClick={() => chooseForContext(choice.id)}
            >
              <span className={styles.choiceLabel}>{choice.label}</span>
              <span className={styles.choiceDetail}>{choice.detail}</span>
            </Button>
          ))}
        </div>
      </section>
    </>
  );
}

/** The file in the active tab, relative to the open folder. */
function activeFile(): string | null {
  const { tabs, activeId } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === activeId);
  const root = useWorkspace.getState().workspace?.root;
  if (tab?.input.kind !== 'file' || !root) return null;
  return relativeTo(root, tab.input.path);
}

/** The connection and model the next message goes to, as a menu. */
function Picker({ disabled }: { disabled: boolean }) {
  const choice = useAgent((state) => state.choice);
  const connections = useConnections((state) => state.state);
  const models = useConnections((state) => state.models);
  // A conversation whose connection was removed goes on with the default one.
  const current = connections
    ? (connectionById(choice.connectionId) ?? connectionById(null))
    : null;

  useEffect(() => {
    if (current && !notReady(current)) loadModels(current.id);
  }, [current]);

  const warm = () => {
    for (const connection of connections?.connections ?? []) {
      if (!notReady(connection)) loadModels(connection.id);
    }
  };

  const open = async () => {
    if (!connections) return;
    warm();
    const picked = await invoke(
      'menu:context',
      pickerMenu(connections.connections, current, choice, useConnections.getState().models),
    ).catch(notifyError);
    if (!picked) return;
    if (picked === 'manage') openSettings('Connections');
    const next = readPick(picked);
    if (next) setChoice(next);
  };

  const label = current
    ? `${connectionTitle(current)} · ${modelName(current, choice.model, models[current.id])}`
    : 'Choose a connection';
  return (
    <button
      type="button"
      className={styles.picker}
      disabled={disabled}
      onPointerEnter={warm}
      onClick={() => void open()}
      {...tip(label, { overflow: true })}
    >
      <span className={styles.pickerLabel}>{label}</span>
      <ChevronDown size={12} strokeWidth={2} aria-hidden />
    </button>
  );
}

/** How full the conversation is; a click offers what can be done about it. */
function ContextMeter() {
  const conversation = useAgent((state) => state.conversation);
  const running = useAgent((state) => state.running);
  const mode = useSettings((state) => state.values['agent.conversations']);
  const askPercent = useSettings((state) => state.values['agent.askThreshold']);
  const size = conversation?.context ?? null;
  const limit = limitFor(mode, askPercent);
  const percent = percentOf(size);
  const started = Boolean(conversation?.turns);
  if (!conversation) return null;

  const open = async () => {
    const picked = await invoke('menu:context', [
      { id: 'size', label: size ? contextLine(size) : 'No size measured yet', enabled: false },
      MENU_SEPARATOR,
      { id: 'compact', label: 'Compact conversation', enabled: started && !running },
      { id: 'handoff', label: 'Hand off to a new conversation', enabled: started && !running },
      { id: 'new', label: 'New conversation', enabled: !running },
      MENU_SEPARATOR,
      { id: 'settings', label: 'Auto conversations settings…' },
    ]).catch(notifyError);
    if (picked === 'compact') sendMessage('/compact', null);
    else if (picked === 'handoff') handOff();
    else if (picked === 'new') newConversation();
    else if (picked === 'settings') openSettings('Agent');
  };

  return (
    <button
      type="button"
      className={styles.contextButton}
      aria-label={meterTitle(size, limit, mode)}
      {...tip(meterTitle(size, limit, mode))}
      onClick={() => void open()}
    >
      <Meter size={size} limit={limit} />
      <span>{percent === null ? '' : `${percent}%`}</span>
    </button>
  );
}

/** Attaches an open PDF or one of the open model's papers to the next message. */
function AttachButton() {
  const attach = async () => {
    const choices = paperChoices();
    const picked = await invoke('menu:context', paperMenu(choices)).catch(notifyError);
    const choice = [...choices.pdfs, ...choices.papers].find((entry) => entry.id === picked);
    if (choice) referencePdf(choice.source, choice.title);
  };
  return (
    <IconButton label="Attach a paper" size="sm" onClick={() => void attach()}>
      <Paperclip size={14} strokeWidth={1.8} />
    </IconButton>
  );
}

/** The papers attached to the next message, each with a button to take it off. */
function References() {
  const references = useAgentDraft((state) => state.references);
  if (!references.length) return null;
  return (
    <ul className={styles.references} aria-label="Attached papers">
      {references.map((reference) => {
        const key = referenceKey(reference);
        return (
          <li key={key} className={styles.reference}>
            <FileText size={12} strokeWidth={1.8} aria-hidden />
            <span className={styles.referenceTitle} {...tip(reference.title, { overflow: true })}>
              {reference.title}
            </span>
            <button
              type="button"
              className={styles.referenceRemove}
              aria-label={`Remove ${reference.title}`}
              {...tip('Remove')}
              onClick={() => dropReference(key)}
            >
              <X size={12} strokeWidth={2} />
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function Composer({ busy, onSend }: { busy: boolean; onSend(): void }) {
  const [text, setText] = useState('');
  const [highlight, setHighlight] = useState(0);
  const input = useRef<HTMLTextAreaElement>(null);
  const running = useAgent((state) => state.running);
  const waiting = useAgent((state) => state.waiting);

  useEffect(() => input.current?.focus(), []);

  const typed = text.trimStart();
  const commands =
    typed.startsWith('/') && !/\s/.test(typed)
      ? SLASH_COMMANDS.filter((command) => command.name.startsWith(typed.toLowerCase()))
      : [];
  const selected = commands[Math.min(highlight, commands.length - 1)];

  const send = (message = text.trim()) => {
    if (!message || busy) return;
    setText('');
    setHighlight(0);
    onSend();
    sendMessage(message, activeFile());
  };

  return (
    <form
      className={styles.composer}
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      {commands.length ? (
        <ul className={styles.commands} role="listbox" aria-label="Commands">
          {commands.map((command) => (
            <li
              key={command.name}
              role="option"
              aria-selected={command === selected}
              className={styles.command}
              onMouseDown={(event) => {
                event.preventDefault();
                send(command.name);
              }}
            >
              <span className={styles.commandName}>{command.name}</span>
              <span className={styles.commandDetail}>{command.detail}</span>
            </li>
          ))}
        </ul>
      ) : null}
      <label htmlFor="agent-message" className={styles.label}>
        Message
      </label>
      <References />
      <textarea
        id="agent-message"
        ref={input}
        className={styles.input}
        value={text}
        rows={3}
        spellCheck
        placeholder="Ask the agent, or type / for commands"
        onChange={(event) => {
          setText(event.target.value);
          setHighlight(0);
        }}
        onKeyDown={(event) => {
          if (commands.length && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
            event.preventDefault();
            const step = event.key === 'ArrowDown' ? 1 : -1;
            setHighlight((index) => (index + step + commands.length) % commands.length);
            return;
          }
          if (commands.length && event.key === 'Tab' && selected) {
            event.preventDefault();
            setText(selected.name);
            return;
          }
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            send(selected ? selected.name : undefined);
          }
          if (event.key === 'Escape' && commands.length) setText('');
        }}
      />
      <div className={styles.bar}>
        <AttachButton />
        <Picker disabled={running} />
        <ContextMeter />
        {running || waiting ? (
          <Button onClick={stopAgent}>{waiting && !running ? 'Drop message' : 'Stop'}</Button>
        ) : (
          <Button type="submit" variant="primary" disabled={!text.trim()}>
            Send
          </Button>
        )}
      </div>
    </form>
  );
}

/** Shown until a connection is set up. */
function NoConnections() {
  return (
    <EmptyState message="Connect an account to use the agent">
      <p className={styles.emptyText}>
        Sign in with a Claude or ChatGPT plan, or add an API key. You can add several and switch
        between them here.
      </p>
      <Button variant="primary" onClick={() => openSettings('Connections')}>
        Add a connection
      </Button>
    </EmptyState>
  );
}

export function AgentView() {
  const items = useAgent((state) => state.items);
  const running = useAgent((state) => state.running);
  const status = useAgent((state) => state.status);
  const waiting = useAgent((state) => state.waiting);
  const earlier = useAgent((state) => state.earlier);
  const conversation = useAgent((state) => state.conversation);
  const page = useAgentPage((state) => state.page);
  const connections = useConnections((state) => state.state);
  const log = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  useEffect(() => {
    syncAgent();
    checkConnections();
  }, []);

  useLayoutEffect(() => {
    const element = log.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [items, running, status, waiting]);

  if (page === 'history') return <Conversations />;

  const none = connections !== null && connections.connections.length === 0;
  const empty = items.length === 0 && !running && !earlier && !conversation?.standingText;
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
        {none && empty ? (
          <NoConnections />
        ) : empty ? (
          <EmptyState message="No conversation" />
        ) : (
          <>
            {conversation?.standingText ? (
              <Continued
                title={conversation.previousTitle}
                text={conversation.standingText}
                earlier={earlier?.title === conversation.previousTitle ? earlier.items : null}
              />
            ) : earlier ? (
              <Earlier title={earlier.title} items={earlier.items} />
            ) : null}
            {items.map((item) => (
              <Item key={item.id} item={item} />
            ))}
          </>
        )}
        {waiting && !running ? <LimitCard text={waiting.text} size={waiting.context} /> : null}
        {status ? (
          <p className={styles.working}>{status}</p>
        ) : isWaiting(items, running) ? (
          <p className={styles.working}>Working</p>
        ) : null}
      </div>
      <Composer
        busy={running || Boolean(waiting)}
        onSend={() => {
          pinned.current = true;
        }}
      />
    </>
  );
}
