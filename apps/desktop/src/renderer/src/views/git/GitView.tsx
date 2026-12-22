import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  FileText,
  GitBranch,
  Layers,
  Minus,
  Pencil,
  Plus,
  RefreshCw,
  Undo2,
} from 'lucide-react';
import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import {
  changeWord,
  commitMessage,
  foldableCount,
  type GitChange,
  type GitCommit,
  type ReadyOverview,
} from '@shared/git';
import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';
import { invoke } from '../../lib/bridge';
import { formatBinding } from '../../commands/keybindings';
import { commitFromBox, pullWith, runGit, useGit } from '../../state/git';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import { SideView } from '../../ui/SideList';
import { confirmDiscard, openChange, openCommit, openFile } from './actions';
import { compactAge, splitPath } from './diff';
import styles from './Git.module.css';
import { tip } from '../../ui/Tooltip';

/** Chooses a branch from a menu, or asks for the name of a new one. */
async function pickBranch(view: ReadyOverview, onNew: () => void): Promise<void> {
  const items: (MenuItemSpec | typeof MENU_SEPARATOR)[] = [
    { id: 'new', label: 'New branch…' },
    MENU_SEPARATOR,
    ...view.branches.map((name) => ({
      id: `local:${name}`,
      label: name === view.branch ? `${name}  (current)` : name,
      enabled: name !== view.branch,
    })),
  ];
  if (view.remoteBranches.length) {
    items.push(
      MENU_SEPARATOR,
      ...view.remoteBranches.map((name) => ({ id: `remote:${name}`, label: name })),
    );
  }
  const picked = await invoke('menu:context', items).catch(notifyError);
  if (!picked) return;
  if (picked === 'new') onNew();
  else if (picked.startsWith('local:')) {
    void runGit('Switching', () => invoke('git:switch', picked.slice(6), false));
  } else if (picked.startsWith('remote:')) {
    void runGit('Switching', () => invoke('git:switch', picked.slice(7), true));
  }
}

function NewBranch({ onDone }: { onDone(): void }) {
  const [name, setName] = useState('');
  const create = async () => {
    const result = await runGit('Creating the branch', () => invoke('git:branch', name));
    if (result?.ok) onDone();
  };
  return (
    <form
      className={styles.inlineForm}
      onSubmit={(event) => {
        event.preventDefault();
        void create();
      }}
    >
      <input
        className={styles.field}
        // Opening the form is a request to type into it.
        autoFocus
        aria-label="New branch name"
        placeholder="New branch name"
        spellCheck={false}
        value={name}
        onChange={(event) => setName(event.target.value)}
        onKeyDown={(event) => event.key === 'Escape' && onDone()}
      />
      <Button type="submit" variant="primary" disabled={!name.trim()}>
        Create
      </Button>
      <Button onClick={onDone}>Cancel</Button>
    </form>
  );
}

/** The branch, how it stands against its upstream, and pull and push. */
function BranchBar({ view }: { view: ReadyOverview }) {
  const working = useGit((state) => state.busy);
  // Pull and push wait while a merge or rebase is stopped halfway.
  const busy = working ?? (view.stopped ? 'Stopped' : null);
  const [naming, setNaming] = useState(false);
  const label = view.branch ?? `Detached at ${view.head ?? '?'}`;
  let sync: string;
  if (view.upstream) {
    const parts = [view.upstream];
    if (view.ahead) parts.push(`${view.ahead} to push`);
    if (view.behind) parts.push(`${view.behind} to pull`);
    if (!view.ahead && !view.behind) parts.push('in sync');
    sync = parts.join(' · ');
  } else if (view.remotes.length)
    sync = view.unborn ? 'No commits yet' : `Not published to ${view.remotes[0]}`;
  else sync = 'No remote: commits stay on this computer';

  return (
    <div className={styles.branchBar}>
      <div className={styles.branchRow}>
        <button
          type="button"
          className={styles.branchButton}
          {...tip('Switch branch')}
          onClick={() => void pickBranch(view, () => setNaming(true))}
        >
          <GitBranch size={14} strokeWidth={1.8} aria-hidden />
          <span className={styles.branchName}>{label}</span>
          <ChevronDown size={12} strokeWidth={2} aria-hidden />
        </button>
        <div className={styles.syncButtons}>
          {view.remotes.length ? (
            <IconButton
              label={working ?? 'Fetch'}
              size="sm"
              disabled={Boolean(working)}
              onClick={() => void runGit('Fetching', () => invoke('git:fetch'))}
            >
              <RefreshCw
                size={13}
                strokeWidth={1.8}
                className={busy === 'Fetching' ? styles.spin : undefined}
              />
            </IconButton>
          ) : null}
          {view.upstream ? (
            <button
              type="button"
              className={styles.syncButton}
              disabled={Boolean(busy)}
              {...tip(`Pull from ${view.upstream}`)}
              onClick={() => void pullWith(null)}
            >
              <ArrowDown size={13} strokeWidth={2} aria-hidden />
              {busy === 'Pulling' ? 'Pulling' : view.behind ? view.behind : 'Pull'}
            </button>
          ) : null}
          {view.remotes.length && !view.unborn ? (
            <button
              type="button"
              className={styles.syncButton}
              data-primary={view.ahead > 0 || !view.upstream || undefined}
              disabled={Boolean(busy)}
              {...tip(
                view.upstream
                  ? `Push to ${view.upstream}`
                  : `Publish ${view.branch ?? 'this branch'}`,
              )}
              onClick={() => void runGit('Pushing', () => invoke('git:push'))}
            >
              <ArrowUp size={13} strokeWidth={2} aria-hidden />
              {busy === 'Pushing'
                ? 'Pushing'
                : !view.upstream
                  ? 'Publish'
                  : view.ahead
                    ? view.ahead
                    : 'Push'}
            </button>
          ) : null}
        </div>
      </div>
      <p className={styles.sync}>{sync}</p>
      {naming ? <NewBranch onDone={() => setNaming(false)} /> : null}
    </div>
  );
}

const STOPPED_WORDS = {
  merge: 'Merging',
  rebase: 'Rebasing',
  'cherry-pick': 'Cherry-picking',
  revert: 'Reverting',
} as const;

function StoppedBanner({ view }: { view: ReadyOverview }) {
  const stopped = view.stopped!;
  const busy = useGit((state) => state.busy);
  const conflicts = view.conflicted.length;
  return (
    <div className={styles.banner} data-tone="warn" role="status">
      <p className={styles.bannerTitle}>
        {STOPPED_WORDS[stopped.op]}
        {stopped.what ? ` ${stopped.what}` : ''}
      </p>
      <p className={styles.bannerText}>
        {conflicts
          ? `${conflicts} ${conflicts === 1 ? 'file is' : 'files are'} in conflict. Open each one, keep the lines you want, remove the markers, then mark it resolved.`
          : `Every conflict is resolved. Finish the ${stopped.op} to commit it.`}
        {stopped.stashed ? ' Your uncommitted changes come back when it ends.' : ''}
      </p>
      <div className={styles.bannerActions}>
        <Button
          disabled={Boolean(busy)}
          onClick={() => void runGit('Aborting', () => invoke('git:abort'))}
        >
          Abort
        </Button>
        <Button
          variant="primary"
          disabled={Boolean(busy) || conflicts > 0}
          onClick={() => void runGit('Finishing', () => invoke('git:continue'))}
        >
          Finish {stopped.op}
        </Button>
      </div>
    </div>
  );
}

/** A pull found uncommitted changes: what should happen to them. */
function AskBanner() {
  const ask = useGit((state) => state.ask)!;
  const message = useGit((state) => state.message);
  const dismiss = useGit((state) => state.dismissAsk);
  return (
    <div className={styles.banner} role="dialog" aria-label="Uncommitted changes">
      <p className={styles.bannerTitle}>
        {ask.files} {ask.files === 1 ? 'file has' : 'files have'} uncommitted changes
      </p>
      <p className={styles.bannerText}>What should the pull do with them?</p>
      <div className={styles.choiceList}>
        <button type="button" className={styles.choice} onClick={() => void pullWith('stash')}>
          <strong>Put them aside</strong>
          <span>They come back after the pull, uncommitted.</span>
        </button>
        <button
          type="button"
          className={styles.choice}
          disabled={!message.trim()}
          onClick={() => void pullWith('commit')}
        >
          <strong>Commit them first</strong>
          <span>
            {message.trim()
              ? 'With the message in the box below.'
              : 'Write a message in the box below first.'}
          </span>
        </button>
        {ask.canAmend ? (
          <button type="button" className={styles.choice} onClick={() => void pullWith('amend')}>
            <strong>Add them to the last commit</strong>
            <span>It is not pushed yet, so it can still change.</span>
          </button>
        ) : null}
      </div>
      <div className={styles.bannerActions}>
        <Button onClick={dismiss}>Cancel</Button>
      </div>
    </div>
  );
}

function IdentityForm({ view }: { view: ReadyOverview }) {
  const dismiss = useGit((state) => state.dismissIdentity);
  const [name, setName] = useState(view.identity.name ?? '');
  const [email, setEmail] = useState(view.identity.email ?? '');
  const [everywhere, setEverywhere] = useState(true);
  const nameId = useId();
  const emailId = useId();
  const save = async () => {
    const result = await runGit('Saving', () => invoke('git:identity', name, email, everywhere));
    if (result?.ok) dismiss();
  };
  return (
    <form
      className={styles.banner}
      onSubmit={(event) => {
        event.preventDefault();
        void save();
      }}
    >
      <p className={styles.bannerTitle}>Who is committing?</p>
      <p className={styles.bannerText}>Git records a name and an email with every commit.</p>
      <label htmlFor={nameId} className={styles.fieldLabel}>
        Name
      </label>
      <input
        id={nameId}
        className={styles.field}
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      <label htmlFor={emailId} className={styles.fieldLabel}>
        Email
      </label>
      <input
        id={emailId}
        className={styles.field}
        type="email"
        value={email}
        onChange={(event) => setEmail(event.target.value)}
      />
      <label className={styles.check}>
        <input
          type="checkbox"
          checked={everywhere}
          onChange={(event) => setEverywhere(event.target.checked)}
        />
        Use for every repository on this computer
      </label>
      <div className={styles.bannerActions}>
        <Button onClick={dismiss}>Cancel</Button>
        <Button type="submit" variant="primary" disabled={!name.trim() || !email.trim()}>
          Save
        </Button>
      </div>
    </form>
  );
}

/** Ctrl+Enter, or Command+Enter on a Mac, sends a message that can hold several lines. */
function sends(event: KeyboardEvent): boolean {
  return event.key === 'Enter' && (event.ctrlKey || event.metaKey);
}

function CommitBox({ view }: { view: ReadyOverview }) {
  const message = useGit((state) => state.message);
  const amend = useGit((state) => state.amend);
  const busy = useGit((state) => state.busy);
  const setMessage = useGit((state) => state.setMessage);
  const setAmend = useGit((state) => state.setAmend);
  const newest = view.commits[0];
  const canAmend = Boolean(newest && !newest.pushed && !newest.merge && !view.stopped);
  const changed = view.staged.length + view.unstaged.length;
  let label: string;
  if (amend)
    label = view.staged.length ? `Amend with ${view.staged.length} staged` : 'Amend message';
  else if (view.staged.length) label = `Commit ${view.staged.length} staged`;
  else label = changed ? `Commit all ${changed}` : 'Commit';
  const disabled =
    Boolean(busy) || !message.trim() || view.conflicted.length > 0 || (!amend && changed === 0);

  return (
    <form
      className={styles.commitBox}
      onSubmit={(event) => {
        event.preventDefault();
        if (!disabled) void commitFromBox();
      }}
    >
      <textarea
        className={styles.message}
        aria-label="Commit message"
        placeholder={`Commit message (${formatBinding('Mod+Enter')} to commit)`}
        rows={message.includes('\n') ? 4 : 2}
        spellCheck
        value={message}
        onChange={(event) => setMessage(event.target.value)}
        onKeyDown={(event) => {
          if (sends(event) && !disabled) {
            event.preventDefault();
            void commitFromBox();
          }
        }}
      />
      <Button type="submit" variant="primary" disabled={disabled} className={styles.commitButton}>
        {busy === 'Committing' || busy === 'Amending' ? busy : label}
      </Button>
      {canAmend ? (
        <label className={styles.check}>
          <input
            type="checkbox"
            checked={amend}
            onChange={(event) => {
              setAmend(event.target.checked);
              if (event.target.checked && !message.trim() && newest) {
                setMessage(commitMessage(newest));
              }
            }}
          />
          Amend the last commit
        </label>
      ) : null}
    </form>
  );
}

function Section({
  title,
  count,
  actions,
  children,
}: {
  title: string;
  count?: number;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h3 className={styles.sectionTitle}>
          {title}
          {count !== undefined ? <span className={styles.count}>{count}</span> : null}
        </h3>
        {actions ? <div className={styles.sectionActions}>{actions}</div> : null}
      </div>
      {children}
    </section>
  );
}

type Bucket = 'conflict' | 'staged' | 'unstaged';

function ChangeRow({ root, change, bucket }: { root: string; change: GitChange; bucket: Bucket }) {
  const busy = useGit((state) => state.busy);
  const { name, dir } = splitPath(change.path);
  const stage = () => void runGit('Staging', () => invoke('git:stage', [change.path]));
  return (
    <li className={styles.row}>
      <button
        type="button"
        className={styles.rowMain}
        {...tip(
          `${changeWord(change.code)}: ${change.path}${change.from ? ` (from ${change.from})` : ''}`,
        )}
        onClick={() => openChange(root, change, bucket === 'staged')}
      >
        <span className={styles.code} data-code={change.code} aria-label={changeWord(change.code)}>
          {change.code === '?' ? 'N' : change.code}
        </span>
        <span className={styles.rowName}>{name}</span>
        {dir ? <span className={styles.rowDir}>{dir}</span> : null}
      </button>
      <span className={styles.rowActions}>
        {change.code !== 'D' && !change.path.endsWith('/') ? (
          <IconButton label="Open file" size="sm" onClick={() => openFile(root, change.path)}>
            <FileText size={13} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        {bucket === 'conflict' ? (
          <IconButton
            label="Mark as resolved"
            size="sm"
            disabled={Boolean(busy)}
            onClick={() => void runGit('Marking', () => invoke('git:resolve', change.path))}
          >
            <Check size={13} strokeWidth={2} />
          </IconButton>
        ) : null}
        {bucket === 'unstaged' ? (
          <>
            <IconButton
              label="Discard changes"
              size="sm"
              disabled={Boolean(busy)}
              onClick={() => {
                void confirmDiscard([change.path]).then((yes) => {
                  if (yes) void runGit('Discarding', () => invoke('git:discard', [change.path]));
                });
              }}
            >
              <Undo2 size={13} strokeWidth={1.8} />
            </IconButton>
            <IconButton label="Stage" size="sm" disabled={Boolean(busy)} onClick={stage}>
              <Plus size={14} strokeWidth={1.8} />
            </IconButton>
          </>
        ) : null}
        {bucket === 'staged' ? (
          <IconButton
            label="Unstage"
            size="sm"
            disabled={Boolean(busy)}
            onClick={() => void runGit('Unstaging', () => invoke('git:unstage', [change.path]))}
          >
            <Minus size={14} strokeWidth={1.8} />
          </IconButton>
        ) : null}
      </span>
    </li>
  );
}

function Changes({ view }: { view: ReadyOverview }) {
  const busy = useGit((state) => state.busy);
  const paths = (changes: GitChange[]) => changes.map((change) => change.path);
  return (
    <>
      {view.conflicted.length ? (
        <Section title="Conflicts" count={view.conflicted.length}>
          <ul className={styles.rows}>
            {view.conflicted.map((change) => (
              <ChangeRow key={change.path} root={view.root} change={change} bucket="conflict" />
            ))}
          </ul>
        </Section>
      ) : null}
      {view.staged.length ? (
        <Section
          title="Staged"
          count={view.staged.length}
          actions={
            <IconButton
              label="Unstage all"
              size="sm"
              disabled={Boolean(busy)}
              onClick={() =>
                void runGit('Unstaging', () => invoke('git:unstage', paths(view.staged)))
              }
            >
              <Minus size={14} strokeWidth={1.8} />
            </IconButton>
          }
        >
          <ul className={styles.rows}>
            {view.staged.map((change) => (
              <ChangeRow key={change.path} root={view.root} change={change} bucket="staged" />
            ))}
          </ul>
        </Section>
      ) : null}
      <Section
        title="Changes"
        count={view.unstaged.length}
        actions={
          view.unstaged.length ? (
            <>
              <IconButton
                label="Discard all changes"
                size="sm"
                disabled={Boolean(busy)}
                onClick={() => {
                  const all = paths(view.unstaged);
                  void confirmDiscard(all).then((yes) => {
                    if (yes) void runGit('Discarding', () => invoke('git:discard', all));
                  });
                }}
              >
                <Undo2 size={13} strokeWidth={1.8} />
              </IconButton>
              <IconButton
                label="Stage all"
                size="sm"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runGit('Staging', () => invoke('git:stage', paths(view.unstaged)))
                }
              >
                <Plus size={14} strokeWidth={1.8} />
              </IconButton>
            </>
          ) : null
        }
      >
        {view.unstaged.length ? (
          <ul className={styles.rows}>
            {view.unstaged.map((change) => (
              <ChangeRow key={change.path} root={view.root} change={change} bucket="unstaged" />
            ))}
          </ul>
        ) : (
          <p className={styles.quiet}>
            {view.staged.length || view.conflicted.length
              ? 'Nothing else changed.'
              : 'No uncommitted changes.'}
          </p>
        )}
      </Section>
    </>
  );
}

/** Rows for a box that holds a commit message: all of a short one, a long one scrolls. */
function messageRows(text: string): number {
  return Math.min(8, Math.max(2, text.split('\n').length));
}

/** Changing the newest commit's message, description included, in its own row. */
function RewordForm({ commit, onDone }: { commit: GitCommit; onDone(): void }) {
  const [text, setText] = useState(() => commitMessage(commit));
  const busy = useGit((state) => state.busy);
  const disabled = Boolean(busy) || !text.trim();
  const save = async () => {
    const result = await runGit('Rewording', () => invoke('git:reword', commit.sha, text));
    if (result?.ok) onDone();
  };
  return (
    <form
      className={styles.reword}
      onSubmit={(event) => {
        event.preventDefault();
        void save();
      }}
    >
      <textarea
        className={styles.message}
        autoFocus
        aria-label="New commit message"
        rows={messageRows(text)}
        spellCheck
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Escape') onDone();
          else if (sends(event) && !disabled) {
            event.preventDefault();
            void save();
          }
        }}
      />
      <div className={styles.bannerActions}>
        <Button onClick={onDone}>Cancel</Button>
        <Button
          type="submit"
          variant="primary"
          disabled={disabled}
          {...tip('Save message', { keys: formatBinding('Mod+Enter') })}
        >
          Save
        </Button>
      </div>
    </form>
  );
}

function FoldForm({ view, onDone }: { view: ReadyOverview; onDone(): void }) {
  const foldable = foldableCount(view);
  const [howMany, setHowMany] = useState(foldable);
  const [message, setMessage] = useState('');
  const touched = useRef(false);
  const countId = useId();

  // The folded commits' messages, oldest first, until the user writes their own. The oldest
  // one's subject becomes the subject; a blank line sets the rest apart as the description.
  useEffect(() => {
    if (touched.current) return;
    setMessage(view.commits.slice(0, howMany).map(commitMessage).reverse().join('\n\n'));
  }, [howMany, view.commits]);

  const fold = async () => {
    const result = await runGit('Folding', () => invoke('git:squash', howMany, message));
    if (result?.ok) onDone();
  };
  return (
    <form
      className={styles.banner}
      onSubmit={(event) => {
        event.preventDefault();
        void fold();
      }}
    >
      <p className={styles.bannerTitle}>Fold commits into one</p>
      <div className={styles.foldCount}>
        <label htmlFor={countId}>Newest</label>
        <select
          id={countId}
          className={styles.select}
          value={howMany}
          onChange={(event) => setHowMany(Number(event.target.value))}
        >
          {Array.from({ length: foldable - 1 }, (_, index) => index + 2).map((value) => (
            <option key={value} value={value}>
              {value}
            </option>
          ))}
        </select>
        <span>unpushed commits</span>
      </div>
      <textarea
        className={styles.message}
        aria-label="Message for the folded commit"
        rows={messageRows(message)}
        value={message}
        onChange={(event) => {
          touched.current = true;
          setMessage(event.target.value);
        }}
      />
      <p className={styles.bannerText}>
        The files stay exactly as they are; only the history changes.
      </p>
      <div className={styles.bannerActions}>
        <Button onClick={onDone}>Cancel</Button>
        <Button type="submit" variant="primary" disabled={!message.trim()}>
          Fold {howMany}
        </Button>
      </div>
    </form>
  );
}

function History({ view }: { view: ReadyOverview }) {
  const busy = useGit((state) => state.busy);
  const [rewording, setRewording] = useState(false);
  const [folding, setFolding] = useState(false);
  const foldable = foldableCount(view);
  const newest = view.commits[0];
  const editable = newest && !newest.pushed && !view.stopped ? newest.sha : null;
  const firstPushed = view.commits.findIndex((entry) => entry.pushed);
  const remote = view.upstream ?? view.remotes[0] ?? null;

  if (view.unborn) {
    return (
      <Section title="Commits">
        <p className={styles.quiet}>No commits yet. Your first commit starts the history.</p>
      </Section>
    );
  }
  return (
    <Section
      title="Commits"
      actions={
        foldable >= 2 && !view.stopped ? (
          <IconButton
            label="Fold unpushed commits"
            size="sm"
            active={folding}
            disabled={Boolean(busy)}
            onClick={() => setFolding((open) => !open)}
          >
            <Layers size={13} strokeWidth={1.8} />
          </IconButton>
        ) : null
      }
    >
      {folding ? <FoldForm view={view} onDone={() => setFolding(false)} /> : null}
      <ol className={styles.rail}>
        {view.commits.map((entry, index) => (
          <li key={entry.sha} className={styles.commitItem}>
            {index === firstPushed && firstPushed > 0 && remote ? (
              <p className={styles.railMark}>On {remote}</p>
            ) : null}
            {rewording && entry.sha === editable ? (
              <RewordForm commit={entry} onDone={() => setRewording(false)} />
            ) : (
              <div
                className={styles.commitRow}
                data-pushed={entry.pushed || undefined}
                data-merge={entry.merge || undefined}
              >
                <span className={styles.dot} aria-hidden />
                <button
                  type="button"
                  className={styles.commitMain}
                  {...tip(
                    `${entry.subject}\n${entry.author} · ${entry.shortSha}${entry.pushed ? '' : ' · not pushed'}`,
                  )}
                  onClick={() => openCommit(view.root, entry.sha)}
                  onDoubleClick={() => entry.sha === editable && setRewording(true)}
                >
                  <span className={styles.commitSubject}>{entry.subject}</span>
                  <span className={styles.commitAge}>{compactAge(entry.date)}</span>
                </button>
                {entry.sha === editable ? (
                  <span className={styles.rowActions}>
                    <IconButton label="Edit message" size="sm" onClick={() => setRewording(true)}>
                      <Pencil size={12} strokeWidth={1.8} />
                    </IconButton>
                    {!entry.merge ? (
                      <IconButton
                        label="Undo commit"
                        size="sm"
                        disabled={Boolean(busy)}
                        onClick={() => void runGit('Undoing', () => invoke('git:uncommit'))}
                      >
                        <Undo2 size={12} strokeWidth={1.8} />
                      </IconButton>
                    ) : null}
                  </span>
                ) : null}
              </div>
            )}
          </li>
        ))}
      </ol>
      {view.more ? (
        <p className={styles.quiet}>Older commits are in the terminal with git log.</p>
      ) : null}
    </Section>
  );
}

function Ready({ view }: { view: ReadyOverview }) {
  const ask = useGit((state) => state.ask);
  const needsIdentity = useGit((state) => state.needsIdentity);
  return (
    <SideView>
      <BranchBar view={view} />
      {view.stopped ? <StoppedBanner view={view} /> : null}
      {ask ? <AskBanner /> : null}
      {needsIdentity ? <IdentityForm view={view} /> : null}
      {view.stopped ? null : <CommitBox view={view} />}
      <Changes view={view} />
      <History view={view} />
    </SideView>
  );
}

/** The Source Control side view: the open folder's repository. */
export function GitView() {
  const overview = useGit((state) => state.overview);
  const busy = useGit((state) => state.busy);
  if (!overview) return null;
  switch (overview.state) {
    case 'no-folder':
      return <EmptyState message="Open a folder to see its Git repository." />;
    case 'no-git':
      return <EmptyState message={overview.message} />;
    case 'no-repo':
      return (
        <EmptyState message="This folder is not a Git repository. Create one to keep a history of your changes.">
          <Button
            variant="primary"
            disabled={Boolean(busy)}
            onClick={() => void runGit('Creating', () => invoke('git:init'))}
          >
            Create repository
          </Button>
        </EmptyState>
      );
    case 'ready':
      return <Ready view={overview} />;
  }
}
