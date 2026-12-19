import { ChevronRight, KeyRound, Plus, Server, UserRound } from 'lucide-react';
import { useEffect, useId, useState } from 'react';
import {
  SERVICE_ORDER,
  SERVICES,
  type Connection,
  type ConnectionChanges,
  type ConnectionService,
  type ConnectionUsage,
  type NewConnection,
} from '@shared/connections';
import { invoke } from '../../lib/bridge';
import {
  checkConnections,
  connectionAction,
  loadModels,
  useConnections,
} from '../../state/connections';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { notReady } from '../agent/picker';
import styles from './Connections.module.css';
import settingsStyles from './SettingsEditor.module.css';

const STATUS_WORDS: Record<Connection['status'], string> = {
  ready: 'Ready',
  'signed-out': 'Signed out',
  'signing-in': 'Signing in',
  'missing-cli': 'Not installed',
  error: 'Needs attention',
};

function statusWord(connection: Connection): string {
  if (connection.status === 'signed-out' && SERVICES[connection.service].kind !== 'subscription') {
    return SERVICES[connection.service].kind === 'api-key' ? 'No key' : 'No address';
  }
  return STATUS_WORDS[connection.status];
}

/** "Claude · you@example.com · Max". */
function subtitle(connection: Connection): string {
  const info = SERVICES[connection.service];
  const parts: string[] = [info.name];
  if (connection.account) parts.push(connection.account);
  else if (info.kind === 'endpoint' && connection.baseUrl) parts.push(connection.baseUrl);
  if (connection.shared && info.cli) parts.push(`${info.cli.name}’s own sign-in`);
  return parts.join(' · ');
}

function timeOf(iso: string | null): string {
  if (!iso) return '';
  const date = new Date(iso);
  const sameDay = date.toDateString() === new Date().toDateString();
  return sameDay
    ? date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
    : date.toLocaleDateString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' });
}

/** A ChatGPT plan's usage limits, as Codex reports them. */
function Usage({ connection }: { connection: Connection }) {
  const [usage, setUsage] = useState<ConnectionUsage | null>(null);
  useEffect(() => {
    if (connection.service !== 'codex' || connection.status !== 'ready') return;
    invoke('connections:usage', connection.id).then(setUsage).catch(notifyError);
  }, [connection.id, connection.service, connection.status]);
  if (!usage?.windows.length) return null;
  return (
    <div className={styles.usage} aria-label="Plan usage">
      {usage.windows.map((window) => (
        <div key={window.label} className={styles.usageRow}>
          <span className={styles.usageLabel}>{window.label}</span>
          <span className={styles.usageBar} aria-hidden>
            <span style={{ width: `${Math.min(100, window.usedPercent)}%` }} />
          </span>
          <span className={styles.usageText}>
            {Math.round(100 - window.usedPercent)}% left
            {window.resetsAt ? ` · resets ${timeOf(window.resetsAt)}` : ''}
          </span>
        </div>
      ))}
    </div>
  );
}

/** A sign-in in progress: the page to finish it on and, when asked, the code to paste. */
function SignInProgress({ connection }: { connection: Connection }) {
  const signIn = useConnections((state) => state.signIns[connection.id]);
  const [code, setCode] = useState('');
  const codeId = useId();
  if (!signIn) return null;
  const cli = SERVICES[connection.service].cli?.name ?? 'The CLI';
  return (
    <div className={styles.signIn}>
      <p className={styles.signInText}>
        {signIn.url
          ? 'Finish signing in on the page that opened in your browser. This card updates when it is done.'
          : `Waiting for ${cli} to start the sign-in…`}
      </p>
      {signIn.wantsCode ? (
        <div className={settingsStyles.inline}>
          <label htmlFor={codeId} className={styles.hidden}>
            Code from the sign-in page
          </label>
          <input
            id={codeId}
            className={settingsStyles.input}
            placeholder="Code from the sign-in page"
            autoComplete="off"
            spellCheck={false}
            value={code}
            onChange={(event) => setCode(event.target.value)}
          />
          <Button
            disabled={!code.trim()}
            onClick={() => {
              void invoke('connections:signInCode', connection.id, code).catch(notifyError);
              setCode('');
            }}
          >
            Submit code
          </Button>
        </div>
      ) : null}
      <div className={styles.buttons}>
        {signIn.url ? (
          <Button
            onClick={() => void invoke('connections:openSignIn', connection.id).catch(notifyError)}
          >
            Open the page again
          </Button>
        ) : null}
        {signIn.url ? (
          <Button onClick={() => void invoke('clipboard:write', signIn.url!).catch(notifyError)}>
            Copy link
          </Button>
        ) : null}
        <Button
          onClick={() => void invoke('connections:cancelSignIn', connection.id).catch(notifyError)}
        >
          Cancel
        </Button>
      </div>
      {signIn.output.trim() ? (
        <details className={styles.output}>
          <summary>What {cli} printed</summary>
          <pre>{signIn.output.trim()}</pre>
        </details>
      ) : null}
    </div>
  );
}

/** The model new conversations on this connection start with. */
function ModelField({ connection }: { connection: Connection }) {
  const id = useId();
  const listId = useId();
  const models = useConnections((state) => state.models[connection.id]);
  // Keyed by the saved model, so the draft resets when it changes elsewhere.
  const [draft, setDraft] = useState(connection.model);
  const ready = !notReady(connection);
  useEffect(() => {
    if (ready) loadModels(connection.id);
  }, [connection.id, ready]);
  const save = (model: string) => {
    if (model.trim() === connection.model) return;
    void connectionAction(() => invoke('connections:update', connection.id, { model }));
  };
  const list = Array.isArray(models) ? models : [];
  const fallback = SERVICES[connection.service].defaultModel;
  const subscription = SERVICES[connection.service].kind === 'subscription';

  return (
    <div className={settingsStyles.row}>
      <label htmlFor={id} className={settingsStyles.label}>
        Model for new conversations
      </label>
      {subscription && list.length ? (
        <select
          id={id}
          className={settingsStyles.select}
          value={connection.model}
          onChange={(event) => save(event.target.value)}
        >
          <option value="">Default</option>
          {list.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
          {connection.model && !list.some((model) => model.id === connection.model) ? (
            <option value={connection.model}>{connection.model}</option>
          ) : null}
        </select>
      ) : (
        <div className={settingsStyles.inline}>
          <input
            id={id}
            className={settingsStyles.input}
            list={listId}
            spellCheck={false}
            placeholder={
              fallback && fallback !== 'default' ? fallback : subscription ? 'Default' : 'Model id'
            }
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={() => save(draft)}
            onKeyDown={(event) => event.key === 'Enter' && save(draft)}
          />
          <datalist id={listId}>
            {list.map((model) => (
              <option key={model.id} value={model.id}>
                {model.name}
              </option>
            ))}
          </datalist>
        </div>
      )}
      {models && !Array.isArray(models) && models !== 'loading' ? (
        <span className={settingsStyles.status}>Could not list models: {models.error}</span>
      ) : null}
    </div>
  );
}

/** Fields an API key or endpoint connection keeps: address, key and window. */
function ApiFields({ connection }: { connection: Connection }) {
  const urlId = useId();
  const keyId = useId();
  const windowId = useId();
  const [url, setUrl] = useState(connection.baseUrl);
  const [key, setKey] = useState('');
  const [window, setWindow] = useState(
    connection.contextWindow ? String(connection.contextWindow) : '',
  );
  const endpoint = SERVICES[connection.service].kind === 'endpoint';
  const update = (changes: ConnectionChanges) => invokeUpdate(connection.id, changes);

  return (
    <>
      {endpoint ? (
        <div className={settingsStyles.row}>
          <label htmlFor={urlId} className={settingsStyles.label}>
            Base URL
          </label>
          <input
            id={urlId}
            className={`${settingsStyles.input} ${styles.field}`}
            spellCheck={false}
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            onBlur={() => url !== connection.baseUrl && void update({ baseUrl: url })}
          />
        </div>
      ) : null}
      <div className={settingsStyles.row}>
        <label htmlFor={keyId} className={settingsStyles.label}>
          {endpoint ? 'API key, if the server needs one' : 'API key'}
        </label>
        <div className={settingsStyles.inline}>
          <input
            id={keyId}
            className={settingsStyles.input}
            type="password"
            autoComplete="off"
            spellCheck={false}
            placeholder={connection.hasKey ? 'Stored. Enter a new key to replace it.' : ''}
            value={key}
            onChange={(event) => setKey(event.target.value)}
          />
          <Button
            disabled={!key.trim()}
            onClick={() => {
              void update({ key });
              setKey('');
            }}
          >
            Save
          </Button>
          {connection.hasKey && endpoint ? (
            <Button variant="danger" onClick={() => void update({ key: null })}>
              Remove
            </Button>
          ) : null}
        </div>
      </div>
      <div className={settingsStyles.row}>
        <label htmlFor={windowId} className={settingsStyles.label}>
          Context window
        </label>
        <div className={settingsStyles.inline}>
          <input
            id={windowId}
            className={settingsStyles.input}
            type="number"
            min={1000}
            step={1000}
            placeholder={connection.service === 'anthropic' ? 'As the API lists it' : 'Tokens'}
            value={window}
            style={{ maxWidth: 160 }}
            onChange={(event) => setWindow(event.target.value)}
            onBlur={() => {
              const value = window.trim() ? Number(window) : null;
              if (value !== connection.contextWindow) void update({ contextWindow: value });
            }}
          />
          <span className={settingsStyles.unit}>tokens</span>
        </div>
        <span className={settingsStyles.status}>
          Auto conversations measure against it. Leave it empty when the service lists its models’
          windows.
        </span>
      </div>
    </>
  );
}

function invokeUpdate(id: string, changes: ConnectionChanges) {
  return connectionAction(() => invoke('connections:update', id, changes));
}

function ConnectionCard({ connection, isDefault }: { connection: Connection; isDefault: boolean }) {
  const [open, setOpen] = useState(connection.status !== 'ready');
  const [renaming, setRenaming] = useState(false);
  const [label, setLabel] = useState(connection.label);
  const info = SERVICES[connection.service];
  const subscription = info.kind === 'subscription';
  const signingIn = useConnections((state) => Boolean(state.signIns[connection.id]));

  const remove = async () => {
    const answer = await invoke('dialog:message', {
      message: `Remove ${connection.label}?`,
      detail:
        subscription && !connection.shared
          ? 'TrainLoss forgets this connection and signs it out here. Conversations stay.'
          : 'TrainLoss forgets this connection and its key. Conversations stay.',
      buttons: ['Remove', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
    }).catch(notifyError);
    if (answer === 0) void connectionAction(() => invoke('connections:remove', connection.id));
  };

  const rename = () => {
    setRenaming(false);
    if (label.trim() && label.trim() !== connection.label) {
      void invokeUpdate(connection.id, { label });
    } else setLabel(connection.label);
  };

  return (
    <li className={styles.card} data-status={connection.status}>
      <div className={styles.cardHead}>
        <button
          type="button"
          className={styles.expand}
          aria-expanded={open}
          aria-label={open ? `Hide ${connection.label}` : `Show ${connection.label}`}
          onClick={() => setOpen(!open)}
        >
          <ChevronRight size={13} strokeWidth={2} className={styles.chevron} aria-hidden />
        </button>
        <span className={styles.badge} data-service={connection.service} aria-hidden>
          {subscription ? (
            <UserRound size={15} strokeWidth={1.8} />
          ) : info.kind === 'api-key' ? (
            <KeyRound size={15} strokeWidth={1.8} />
          ) : (
            <Server size={15} strokeWidth={1.8} />
          )}
        </span>
        <div className={styles.names}>
          {renaming ? (
            <input
              className={settingsStyles.input}
              aria-label="Connection name"
              value={label}
              autoFocus
              onChange={(event) => setLabel(event.target.value)}
              onBlur={rename}
              onKeyDown={(event) => {
                if (event.key === 'Enter') rename();
                if (event.key === 'Escape') {
                  setLabel(connection.label);
                  setRenaming(false);
                }
              }}
            />
          ) : (
            <button type="button" className={styles.name} onClick={() => setOpen(!open)}>
              {connection.label}
            </button>
          )}
          <span className={styles.subtitle}>{subtitle(connection)}</span>
        </div>
        {isDefault ? <span className={styles.tag}>Default</span> : null}
        <span className={styles.state} data-status={connection.status}>
          {statusWord(connection)}
        </span>
      </div>

      {connection.detail && connection.status !== 'ready' && !signingIn ? (
        <p className={styles.detail}>{connection.detail}</p>
      ) : null}
      <SignInProgress connection={connection} />

      {open ? (
        <div className={styles.cardBody}>
          {subscription && connection.status === 'ready' ? <Usage connection={connection} /> : null}
          <ModelField key={connection.model} connection={connection} />
          {!subscription ? <ApiFields connection={connection} /> : null}
          <div className={styles.buttons}>
            {subscription && connection.status !== 'ready' && !signingIn ? (
              <Button
                variant="primary"
                disabled={connection.status === 'missing-cli'}
                onClick={() =>
                  void connectionAction(() => invoke('connections:signIn', connection.id))
                }
              >
                Sign in
              </Button>
            ) : null}
            {connection.status === 'missing-cli' || connection.status === 'error' ? (
              <Button onClick={() => void connectionAction(() => invoke('connections:refresh'))}>
                Check again
              </Button>
            ) : null}
            {!isDefault ? (
              <Button
                onClick={() =>
                  void connectionAction(() => invoke('connections:default', connection.id))
                }
              >
                Make default
              </Button>
            ) : null}
            <Button onClick={() => setRenaming(true)}>Rename</Button>
            {subscription && !connection.shared && connection.status === 'ready' ? (
              <Button
                onClick={() =>
                  void connectionAction(() => invoke('connections:signOut', connection.id))
                }
              >
                Sign out
              </Button>
            ) : null}
            <Button variant="danger" onClick={() => void remove()}>
              Remove
            </Button>
          </div>
        </div>
      ) : null}
    </li>
  );
}

type CliInfo = Record<'claude-code' | 'codex', { installed: boolean; version: string | null }>;

/** Adds a connection: a plan to sign in to, an API key, or a server. */
function AddConnection({ onDone }: { onDone(): void }) {
  const [service, setService] = useState<ConnectionService>('claude-code');
  const [label, setLabel] = useState('');
  const [shared, setShared] = useState(false);
  const [key, setKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('http://localhost:11434/v1');
  const [model, setModel] = useState('');
  const [busy, setBusy] = useState(false);
  const [cli, setCli] = useState<CliInfo | null>(null);
  const connections = useConnections((state) => state.state?.connections ?? []);
  const nameId = useId();
  const keyId = useId();
  const urlId = useId();
  const modelId = useId();
  const info = SERVICES[service];
  const subscription = info.kind === 'subscription';
  const cliState = subscription ? cli?.[service as 'claude-code' | 'codex'] : undefined;
  const sharedTaken = connections.some((entry) => entry.service === service && entry.shared);

  useEffect(() => {
    invoke('connections:cli').then(setCli).catch(notifyError);
  }, []);

  const count = connections.filter((entry) => entry.service === service).length;
  const placeholder = count ? `${info.name} ${count + 1}` : info.name;

  const add = async () => {
    setBusy(true);
    const input: NewConnection = {
      service,
      label: label.trim() || placeholder,
      ...(subscription ? { shared: shared && !sharedTaken } : {}),
      ...(key.trim() ? { key } : {}),
      ...(info.kind === 'endpoint' ? { baseUrl } : {}),
      ...(model.trim() ? { model } : {}),
    };
    const added = await connectionAction(() => invoke('connections:add', input));
    setBusy(false);
    if (!added) return;
    onDone();
    // A new sign-in of TrainLoss's own starts at once; a shared one is checked instead.
    if (subscription && added.status !== 'ready' && !input.shared && cliState?.installed) {
      void connectionAction(() => invoke('connections:signIn', added.id));
    }
  };

  const ready =
    (info.kind !== 'api-key' || key.trim()) &&
    (info.kind !== 'endpoint' || (baseUrl.trim() && model.trim())) &&
    (service !== 'openai' && service !== 'google' ? true : model.trim()) &&
    (!subscription || cliState?.installed);

  return (
    <div className={styles.add}>
      <div className={styles.services} role="radiogroup" aria-label="Service">
        {SERVICE_ORDER.map((id) => (
          <button
            key={id}
            type="button"
            role="radio"
            aria-checked={service === id}
            className={styles.service}
            onClick={() => {
              setService(id);
              setModel('');
            }}
          >
            <span className={styles.serviceName}>{SERVICES[id].name}</span>
            <span className={styles.serviceText}>{SERVICES[id].description}</span>
          </button>
        ))}
      </div>

      <div className={settingsStyles.row}>
        <label htmlFor={nameId} className={settingsStyles.label}>
          Name
        </label>
        <input
          id={nameId}
          className={`${settingsStyles.input} ${styles.field}`}
          placeholder={placeholder}
          value={label}
          onChange={(event) => setLabel(event.target.value)}
        />
        <span className={settingsStyles.status}>
          Shown in the agent’s picker, such as Work or Personal.
        </span>
      </div>

      {subscription ? (
        <>
          <fieldset className={styles.choice}>
            <legend className={settingsStyles.label}>Sign-in</legend>
            <label className={settingsStyles.checkbox}>
              <input
                type="radio"
                name="sign-in"
                checked={!shared}
                onChange={() => setShared(false)}
              />
              A new sign-in that TrainLoss keeps for this connection
            </label>
            <label className={settingsStyles.checkbox}>
              <input
                type="radio"
                name="sign-in"
                checked={shared}
                disabled={sharedTaken}
                onChange={() => setShared(true)}
              />
              The sign-in {info.cli!.name} already has on this computer
              {sharedTaken ? ' (already added)' : ''}
            </label>
          </fieldset>
          <p className={settingsStyles.status}>
            {cliState === undefined
              ? `Looking for ${info.cli!.name}…`
              : cliState.installed
                ? `Runs through ${info.cli!.name}${cliState.version ? ` ${cliState.version}` : ''} on this computer. Each new sign-in is a separate account, so several plans can sit side by side.`
                : `${info.cli!.name} is not installed on this computer. Install it, then add the connection.`}
          </p>
        </>
      ) : null}

      {info.kind === 'endpoint' ? (
        <div className={settingsStyles.row}>
          <label htmlFor={urlId} className={settingsStyles.label}>
            Base URL
          </label>
          <input
            id={urlId}
            className={`${settingsStyles.input} ${styles.field}`}
            spellCheck={false}
            value={baseUrl}
            onChange={(event) => setBaseUrl(event.target.value)}
          />
        </div>
      ) : null}

      {!subscription ? (
        <div className={settingsStyles.row}>
          <label htmlFor={keyId} className={settingsStyles.label}>
            {info.kind === 'endpoint' ? 'API key, if the server needs one' : 'API key'}
          </label>
          <input
            id={keyId}
            className={`${settingsStyles.input} ${styles.field}`}
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={key}
            onChange={(event) => setKey(event.target.value)}
          />
          <span className={settingsStyles.status}>Stored encrypted by the operating system.</span>
        </div>
      ) : null}

      {!subscription ? (
        <div className={settingsStyles.row}>
          <label htmlFor={modelId} className={settingsStyles.label}>
            Model
          </label>
          <input
            id={modelId}
            className={`${settingsStyles.input} ${styles.field}`}
            spellCheck={false}
            placeholder={info.defaultModel ?? 'Model id'}
            value={model}
            onChange={(event) => setModel(event.target.value)}
          />
        </div>
      ) : null}

      <div className={styles.buttons}>
        <Button variant="primary" disabled={!ready || busy} onClick={() => void add()}>
          {subscription && !shared ? 'Add and sign in' : 'Add connection'}
        </Button>
        <Button onClick={onDone}>Cancel</Button>
      </div>
    </div>
  );
}

/** Settings > Connections: every account and endpoint the agent can run on. */
export function Connections() {
  const state = useConnections((store) => store.state);
  const [adding, setAdding] = useState(false);

  useEffect(() => checkConnections(true), []);

  if (!state) return null;
  const empty = state.connections.length === 0;
  return (
    <section className={styles.connections} aria-label="Connections">
      <p className={styles.intro}>
        The accounts and endpoints the agent runs on. Add as many as you like, several of one
        service included. Each conversation runs on one, chosen in the agent’s message box.
      </p>
      {empty && !adding ? <p className={styles.empty}>No connections yet.</p> : null}
      {state.connections.length ? (
        <ul className={styles.list}>
          {state.connections.map((connection) => (
            <ConnectionCard
              key={connection.id}
              connection={connection}
              isDefault={connection.id === state.defaultId}
            />
          ))}
        </ul>
      ) : null}
      {adding ? (
        <AddConnection onDone={() => setAdding(false)} />
      ) : (
        <div>
          <Button variant={empty ? 'primary' : 'secondary'} onClick={() => setAdding(true)}>
            <Plus size={13} strokeWidth={2} aria-hidden /> Add connection
          </Button>
        </div>
      )}
      <p className={styles.note}>
        Plans sign in through Claude Code or Codex, which keep the sign-in themselves. TrainLoss
        never sees a password or token. Effort and auto conversations are under Agent.
      </p>
    </section>
  );
}
