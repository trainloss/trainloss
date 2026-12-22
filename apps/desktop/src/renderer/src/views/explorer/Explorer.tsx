import {
  ChevronDown,
  ChevronRight,
  FilePlus,
  FolderPlus,
  ListCollapse,
  RefreshCw,
} from 'lucide-react';
import { useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { MENU_SEPARATOR, type DirEntry, type MenuItemSpec } from '@shared/ipc';
import { renameEntry } from '../../editor/actions';
import { invoke } from '../../lib/bridge';
import { basename, dirname, joinPath, nameProblem, typedNames } from '../../lib/paths';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useTree, visibleRows, type TreeRow } from '../../state/tree';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import { VirtualList } from '../../ui/VirtualList';
import styles from './Explorer.module.css';
import { FileIcon } from './FileIcon';
import { newProject } from './newProject';
import { tip } from '../../ui/Tooltip';

const ROW_HEIGHT = 22;

type Edit =
  | { mode: 'create'; kind: 'file' | 'directory'; parent: string }
  | { mode: 'rename'; target: DirEntry };

type Item = { type: 'row'; row: TreeRow } | { type: 'edit'; depth: number; edit: Edit };

const REVEAL_LABEL: Record<string, string> = {
  win32: 'Reveal in File Explorer',
  darwin: 'Reveal in Finder',
  linux: 'Open containing folder',
};

/** Creates what was typed: a name, or a path such as data/raw/notes.md with its folders. */
async function createEntry(parent: string, names: string[], kind: 'file' | 'directory') {
  const path = names.reduce(joinPath, parent);
  await invoke('fs:create', path, kind);
  let folder = parent;
  for (const name of names.slice(0, -1)) {
    folder = joinPath(folder, name);
    await useTree.getState().expand(folder);
  }
  useTree.getState().select(path);
  if (kind === 'file') useEditors.getState().open({ kind: 'file', path });
}

function NameInput({ edit, onDone }: { edit: Edit; onDone(): void }) {
  const initial = edit.mode === 'rename' ? edit.target.name : '';
  const [value, setValue] = useState(initial);
  const finished = useRef(false);
  const windows = window.trainloss.platform === 'win32';

  const commit = async (leaving: boolean) => {
    if (finished.current) return;
    finished.current = true;
    const name = value.trim();
    const names = edit.mode === 'create' ? typedNames(name, windows) : [name];
    if (!names.length || !name || name === initial) {
      onDone();
      return;
    }
    try {
      const problem = names.map((part) => nameProblem(part, windows)).find(Boolean);
      if (problem) throw new Error(problem);
      if (edit.mode === 'create') await createEntry(edit.parent, names, edit.kind);
      else await renameEntry(edit.target.path, joinPath(dirname(edit.target.path), name));
    } catch (error) {
      notifyError(error);
      // The field stays open to correct the name, unless the user has moved on.
      finished.current = leaving;
      if (!leaving) return;
    }
    onDone();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    event.stopPropagation();
    if (event.key === 'Enter') void commit(false);
    if (event.key === 'Escape') {
      finished.current = true;
      onDone();
    }
  };

  return (
    <input
      className={styles.nameInput}
      aria-label={edit.mode === 'rename' ? 'New name' : 'Name'}
      autoFocus
      spellCheck={false}
      value={value}
      onChange={(event) => setValue(event.target.value)}
      onKeyDown={onKeyDown}
      onBlur={() => void commit(true)}
      onFocus={(event) => {
        const dot = value.lastIndexOf('.');
        event.target.setSelectionRange(0, dot > 0 ? dot : value.length);
      }}
    />
  );
}

function RecentList() {
  const recent = useWorkspace((state) => state.recent);
  const open = useWorkspace((state) => state.open);
  if (recent.length === 0) return null;
  return (
    <section className={styles.recent} aria-label="Recent folders">
      <h3 className={styles.recentTitle}>Recent</h3>
      <ul className={styles.recentList}>
        {recent.map((path) => (
          <li key={path}>
            <button
              type="button"
              className={styles.recentItem}
              {...tip(path)}
              onClick={() => void open(path).catch(notifyError)}
            >
              {basename(path)}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function Explorer() {
  const workspace = useWorkspace((state) => state.workspace);
  const openWorkspace = useWorkspace((state) => state.open);
  const children = useTree((state) => state.children);
  const expanded = useTree((state) => state.expanded);
  const selected = useTree((state) => state.selected);
  const [edit, setEdit] = useState<Edit | null>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const rows = useMemo(
    () => (workspace ? visibleRows(workspace.root, children, expanded) : []),
    [workspace, children, expanded],
  );

  const items = useMemo<Item[]>(() => {
    const list: Item[] = rows.map((row) => ({ type: 'row', row }));
    if (!edit || !workspace) return list;
    if (edit.mode === 'rename') {
      const index = rows.findIndex((row) => row.entry.path === edit.target.path);
      const row = rows[index];
      if (row) list[index] = { type: 'edit', depth: row.depth, edit };
      return list;
    }
    if (edit.parent === workspace.root) {
      list.unshift({ type: 'edit', depth: 0, edit });
      return list;
    }
    const index = rows.findIndex((row) => row.entry.path === edit.parent);
    const parent = rows[index];
    if (parent) list.splice(index + 1, 0, { type: 'edit', depth: parent.depth + 1, edit });
    return list;
  }, [rows, edit, workspace]);

  if (!workspace) {
    return (
      <>
        <EmptyState message="No folder open">
          <Button variant="primary" onClick={() => void openWorkspace().catch(notifyError)}>
            Open folder
          </Button>
          <Button onClick={() => void newProject()}>New project</Button>
        </EmptyState>
        <RecentList />
      </>
    );
  }

  const tree = useTree.getState;

  /** The folder new entries go into: the selected folder, or the selected file's folder. */
  const targetFolder = () => {
    const path = tree().selected;
    if (!path) return workspace.root;
    const row = rows.find((candidate) => candidate.entry.path === path);
    if (!row) return workspace.root;
    return row.entry.kind === 'directory' ? row.entry.path : dirname(row.entry.path);
  };

  const startCreate = async (kind: 'file' | 'directory', parent = targetFolder()) => {
    if (parent !== workspace.root) await tree().expand(parent);
    setEdit({ mode: 'create', kind, parent });
  };

  const activate = (entry: DirEntry) => {
    tree().select(entry.path);
    if (entry.kind === 'directory') tree().toggle(entry.path);
    else useEditors.getState().open({ kind: 'file', path: entry.path });
  };

  const trash = async (entry: DirEntry) => {
    try {
      await invoke('fs:trash', entry.path);
      useEditors.getState().closeDeleted(entry.path);
    } catch (error) {
      notifyError(error);
    }
  };

  const onContextMenu = async (event: MouseEvent, entry: DirEntry) => {
    event.preventDefault();
    tree().select(entry.path);
    const isDir = entry.kind === 'directory';
    const menu: (MenuItemSpec | typeof MENU_SEPARATOR)[] = [
      { id: 'newFile', label: 'New file' },
      { id: 'newFolder', label: 'New folder' },
      MENU_SEPARATOR,
      { id: 'reveal', label: REVEAL_LABEL[window.trainloss.platform] ?? 'Reveal' },
      { id: 'copyPath', label: 'Copy path' },
      MENU_SEPARATOR,
      { id: 'rename', label: 'Rename' },
      { id: 'delete', label: 'Delete' },
    ];
    const choice = await invoke('menu:context', menu);
    const parent = isDir ? entry.path : dirname(entry.path);
    if (choice === 'newFile') void startCreate('file', parent);
    else if (choice === 'newFolder') void startCreate('directory', parent);
    else if (choice === 'reveal') void invoke('shell:reveal', entry.path);
    else if (choice === 'copyPath') void invoke('clipboard:write', entry.path);
    else if (choice === 'rename') setEdit({ mode: 'rename', target: entry });
    else if (choice === 'delete') void trash(entry);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = rows.findIndex((row) => row.entry.path === selected);
    const current = rows[index];
    const select = (row: TreeRow | undefined) => {
      if (!row) return;
      tree().select(row.entry.path);
      const top = rows.indexOf(row) * ROW_HEIGHT;
      const list = listRef.current;
      if (list && (top < list.scrollTop || top + ROW_HEIGHT > list.scrollTop + list.clientHeight)) {
        list.scrollTop = top - list.clientHeight / 2;
      }
    };
    switch (event.key) {
      case 'ArrowDown':
        select(rows[Math.min(index + 1, rows.length - 1)] ?? rows[0]);
        break;
      case 'ArrowUp':
        select(rows[Math.max(index - 1, 0)]);
        break;
      case 'ArrowRight':
        if (current?.entry.kind === 'directory' && !current.expanded) {
          void tree().expand(current.entry.path);
        }
        break;
      case 'ArrowLeft':
        if (current?.expanded) tree().toggle(current.entry.path);
        else if (current)
          select(rows.find((row) => row.entry.path === dirname(current.entry.path)));
        break;
      case 'Enter':
        if (current) activate(current.entry);
        break;
      case 'F2':
        if (current) setEdit({ mode: 'rename', target: current.entry });
        break;
      case 'Delete':
        if (current) void trash(current.entry);
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  const renderItem = (item: Item) => {
    if (item.type === 'edit') {
      const isFolder =
        item.edit.mode === 'create'
          ? item.edit.kind === 'directory'
          : item.edit.target.kind === 'directory';
      return (
        <div key="edit" className={styles.row} style={{ paddingLeft: 8 + item.depth * 12 + 16 }}>
          <span className={styles.icon}>
            <FileIcon name="" kind={isFolder ? 'directory' : 'file'} />
          </span>
          <NameInput edit={item.edit} onDone={() => setEdit(null)} />
        </div>
      );
    }
    const { entry, depth, expanded: isOpen } = item.row;
    const isDir = entry.kind === 'directory';
    return (
      <div
        key={entry.path}
        role="treeitem"
        aria-level={depth + 1}
        aria-expanded={isDir ? isOpen : undefined}
        aria-selected={entry.path === selected}
        className={styles.row}
        style={{ paddingLeft: 8 + depth * 12 }}
        {...tip(entry.path)}
        onClick={() => activate(entry)}
        onContextMenu={(event) => void onContextMenu(event, entry)}
      >
        <span className={styles.chevron}>
          {isDir ? (
            isOpen ? (
              <ChevronDown size={14} strokeWidth={1.8} />
            ) : (
              <ChevronRight size={14} strokeWidth={1.8} />
            )
          ) : null}
        </span>
        <span className={styles.icon}>
          <FileIcon name={entry.name} kind={entry.kind} open={isOpen} />
        </span>
        <span className={styles.name}>{entry.name}</span>
      </div>
    );
  };

  return (
    <div className={styles.explorer}>
      <div className={styles.folderHeader}>
        <span className={styles.folderName} {...tip(workspace.root)}>
          {workspace.name}
        </span>
        <div className={styles.actions}>
          <IconButton label="New file" size="sm" onClick={() => void startCreate('file')}>
            <FilePlus size={15} strokeWidth={1.7} />
          </IconButton>
          <IconButton label="New folder" size="sm" onClick={() => void startCreate('directory')}>
            <FolderPlus size={15} strokeWidth={1.7} />
          </IconButton>
          <IconButton
            label="Refresh"
            size="sm"
            onClick={() => {
              for (const dir of Object.keys(tree().children)) void tree().load(dir);
            }}
          >
            <RefreshCw size={14} strokeWidth={1.7} />
          </IconButton>
          <IconButton
            label="Collapse folders"
            size="sm"
            onClick={() => useTree.setState({ expanded: {} })}
          >
            <ListCollapse size={15} strokeWidth={1.7} />
          </IconButton>
        </div>
      </div>
      <VirtualList
        role="tree"
        aria-label={workspace.name}
        tabIndex={0}
        className={styles.tree}
        listRef={listRef}
        items={items}
        rowHeight={ROW_HEIGHT}
        renderRow={renderItem}
        onKeyDown={onKeyDown}
      />
    </div>
  );
}
