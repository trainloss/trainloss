import {
  checkFolderName,
  checkPackageName,
  type GeneratedProject,
  type ProjectFile,
  type ProjectLayout,
} from '@trainloss/models';
import { File, Folder, FolderPlus, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { createPortal } from 'react-dom';
import type { WrittenFile } from '@shared/ipc';
import { errorMessage, invoke } from '../../../lib/bridge';
import { formatBytes } from '../../../lib/format';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import styles from './GenerateProject.module.css';
import { showInExplorer, whenWorkspaceIs } from './showProject';
import { clashes, freeName, joinPath, scanWorkspace, type WorkspaceScan } from './workspaceScan';
import { tip } from '../../../ui/Tooltip';

/** What the dialog asks the model for. */
export interface ProjectChoices {
  folder: string;
  package: string;
  layout: ProjectLayout;
  /** Whether the project gets a README. */
  readme: boolean;
  /** Whether the project gets a notebook in notebooks/. */
  notebook: boolean;
  /** Each optional file, by the key of its option. */
  include: Record<string, boolean>;
}

/** A file the project can leave out, such as the weights. */
export interface IncludeOption {
  key: string;
  label: string;
  detail: string;
}

interface Props {
  /** The model's name, for the heading. */
  title: string;
  defaultFolder: string;
  defaultPackage: string;
  options: IncludeOption[];
  build(choices: ProjectChoices): GeneratedProject;
  onClose(): void;
}

/**
 * Where the project goes: filling the open folder when it is empty, a new folder in it,
 * a package added to it when it is a Python project, or a folder chosen in a dialog.
 */
type Place = 'here' | 'folder' | 'package' | 'elsewhere';

/** fs:writeFiles takes at most this many files a call. */
const WRITE_BATCH = 64;

function fileSize(file: ProjectFile): number {
  return file.bytes ? file.bytes.length : new TextEncoder().encode(file.text ?? '').length;
}

interface TreeNode {
  name: string;
  path: string;
  size: number;
  children: TreeNode[] | null;
}

function fileTree(files: readonly ProjectFile[]): TreeNode[] {
  const root: TreeNode = { name: '', path: '', size: 0, children: [] };
  for (const file of files) {
    const parts = file.path.split('/');
    let node = root;
    parts.forEach((part, index) => {
      const leaf = index === parts.length - 1;
      let next = node.children!.find((child) => child.name === part && !leaf === !!child.children);
      if (!next) {
        next = {
          name: part,
          path: parts.slice(0, index + 1).join('/'),
          size: 0,
          children: leaf ? null : [],
        };
        node.children!.push(next);
      }
      next.size += fileSize(file);
      node = next;
    });
  }
  const sort = (nodes: TreeNode[]): TreeNode[] =>
    nodes
      .sort((a, b) =>
        !!a.children === !!b.children ? a.name.localeCompare(b.name) : a.children ? -1 : 1,
      )
      .map((node) => (node.children ? { ...node, children: sort(node.children) } : node));
  return sort(root.children!);
}

function TreeRows({ nodes, depth }: { nodes: TreeNode[]; depth: number }) {
  return (
    <>
      {nodes.map((node) => (
        <li key={node.path}>
          <div className={styles.treeRow} style={{ paddingLeft: 8 + depth * 14 }}>
            {node.children ? (
              <Folder size={13} strokeWidth={1.8} className={styles.treeIcon} />
            ) : (
              <File size={13} strokeWidth={1.8} className={styles.treeIcon} />
            )}
            <span className={styles.treeName}>{node.name}</span>
            <span className={styles.treeSize}>{formatBytes(node.size)}</span>
          </div>
          {node.children ? (
            <ul className={styles.tree}>
              <TreeRows nodes={node.children} depth={depth + 1} />
            </ul>
          ) : null}
        </li>
      ))}
    </>
  );
}

/** What the project holds besides the package, for the dialog's subtitle. */
function contents(readme: boolean, notebook: boolean): string {
  const parts = [
    'scripts to train it and run it',
    'tests',
    ...(readme ? ['a README'] : []),
    ...(notebook ? ['a notebook'] : []),
  ];
  return `${parts.slice(0, -1).join(', ')}, and ${parts[parts.length - 1]}`;
}

/** Writes files inside the open folder, a batch at a time. */
async function writeIntoWorkspace(root: string, base: string, files: ProjectFile[]) {
  const written: WrittenFile[] = files.map((file) => ({
    path: joinPath(root, base ? `${base}/${file.path}` : file.path),
    ...(file.bytes ? { bytes: file.bytes } : { text: file.text ?? '' }),
  }));
  for (let start = 0; start < written.length; start += WRITE_BATCH)
    await invoke('fs:writeFiles', written.slice(start, start + WRITE_BATCH));
}

/** Asks where and how to write a model as a Python project, then writes it. */
export function GenerateProject({
  title,
  defaultFolder,
  defaultPackage,
  options,
  build,
  onClose,
}: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [scanned, setScanned] = useState<{ root: string; scan: WorkspaceScan } | null>(null);
  // Each choice is null until the user makes it, and follows the open folder until then.
  const [placeChoice, setPlaceChoice] = useState<Place | null>(null);
  const [folderText, setFolderText] = useState<string | null>(null);
  const [sourceChoice, setSourceChoice] = useState<'src' | '' | null>(null);
  const [openChoice, setOpenChoice] = useState<boolean | null>(null);
  const [pkg, setPkg] = useState(defaultPackage);
  const [readme, setReadme] = useState(true);
  const [notebook, setNotebook] = useState(true);
  const [include, setInclude] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(options.map((option) => [option.key, true])),
  );
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const folderInput = useRef<HTMLInputElement>(null);

  // What the open folder holds decides where the project can go.
  useEffect(() => {
    if (!workspace) return;
    let cancelled = false;
    void scanWorkspace(workspace.root).then((scan) => {
      if (!cancelled) setScanned({ root: workspace.root, scan });
    });
    return () => {
      cancelled = true;
    };
  }, [workspace]);

  const scan = workspace && scanned?.root === workspace.root ? scanned.scan : null;
  const allowed = (option: Place | null): option is Place => {
    switch (option) {
      case 'here':
        return Boolean(scan?.empty);
      case 'folder':
        return Boolean(workspace);
      case 'package':
        return Boolean(scan?.python);
      case 'elsewhere':
        return true;
      default:
        return false;
    }
  };
  const place: Place = allowed(placeChoice)
    ? placeChoice
    : !workspace
      ? 'elsewhere'
      : scan?.empty
        ? 'here'
        : 'folder';
  // The default name skips names the open folder already holds.
  const folder = folderText ?? (scan ? freeName(defaultFolder, scan.names) : defaultFolder);
  const sourceDir = sourceChoice ?? (scan?.src ? 'src' : '');
  const openAfter = openChoice ?? !workspace;

  useEffect(() => {
    folderInput.current?.focus();
    folderInput.current?.select();
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !busy) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [busy, onClose]);

  const layout: ProjectLayout =
    place === 'package' ? { kind: 'package', sourceDir } : { kind: 'standalone' };
  const asPackage = place === 'package';

  const folderProblem = asPackage
    ? null
    : (checkFolderName(folder) ??
      (place === 'folder' && scan?.names.has(folder)
        ? `${workspace?.name} already has a ${folder}.`
        : null));
  const packageProblem = checkPackageName(pkg);

  const project = useMemo(() => {
    if (packageProblem || (!asPackage && checkFolderName(folder))) return null;
    try {
      return {
        value: build({ folder, package: pkg, layout, readme, notebook, include }),
        error: null,
      };
    } catch (error) {
      return { value: null, error: errorMessage(error) };
    }
    // `layout` is rebuilt each render from `place` and `sourceDir`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [build, folder, pkg, place, sourceDir, readme, notebook, include, packageProblem, asPackage]);

  // Paths as they land in the open folder: in the new folder, or among its own files.
  const placedFiles = useMemo(() => {
    const files = project?.value?.files ?? [];
    return place === 'folder'
      ? files.map((file) => ({ ...file, path: `${folder}/${file.path}` }))
      : files;
  }, [project, place, folder]);
  const taken =
    scan && workspace && place !== 'elsewhere' && place !== 'here'
      ? clashes(placedFiles, scan)
      : [];
  const clashProblem =
    asPackage && taken.length
      ? `${taken.join(', ')} ${taken.length === 1 ? 'is' : 'are'} already in ${workspace?.name}. Choose another package name.`
      : null;
  const problem = folderProblem ?? packageProblem ?? clashProblem ?? project?.error ?? null;
  const totalSize = (project?.value?.files ?? []).reduce((sum, file) => sum + fileSize(file), 0);

  const where = (() => {
    if (place === 'elsewhere') return 'In the folder you choose next.';
    if (!workspace) return '';
    if (place === 'here') return `In ${workspace.name}, which is empty.`;
    if (place === 'folder') return `In ${workspace.name}/${folder}.`;
    return `In ${workspace.name}/${project?.value?.packageDir ?? pkg}, with its tests in tests/.`;
  })();

  const generate = async (event?: FormEvent) => {
    event?.preventDefault();
    const generated = project?.value;
    if (!generated || problem || busy) return;
    setBusy(true);
    setFailure(null);
    try {
      if (place === 'elsewhere') {
        const created = await invoke(
          'project:create',
          folder,
          generated.files.map((file) => ({
            path: file.path,
            ...(file.bytes ? { bytes: file.bytes } : { text: file.text ?? '' }),
          })),
          openAfter,
        );
        if (!created) return;
        if (created.opened) {
          useEditors
            .getState()
            .open({ kind: 'file', path: joinPath(created.root, generated.open) });
          if (await whenWorkspaceIs(created.root))
            await showInExplorer(created.root, '', generated.packageDir, generated.open);
        }
        notify(`Created the project in ${created.root}`);
      } else if (workspace) {
        const base = place === 'folder' ? folder : '';
        await writeIntoWorkspace(workspace.root, base, generated.files);
        useEditors.getState().open({
          kind: 'file',
          path: joinPath(workspace.root, base ? `${base}/${generated.open}` : generated.open),
        });
        await showInExplorer(workspace.root, base, generated.packageDir, generated.open);
        notify(
          place === 'package'
            ? `Added ${generated.packageDir} to ${workspace.name}`
            : `Created ${base || workspace.name}${base ? ` in ${workspace.name}` : ''}`,
        );
      }
      onClose();
    } catch (error) {
      setFailure(errorMessage(error));
    } finally {
      setBusy(false);
    }
  };

  const places: { id: Place; label: string; detail: string }[] = [];
  if (workspace && scan?.empty)
    places.push({
      id: 'here',
      label: `Fill ${workspace.name}`,
      detail: 'The open folder is empty, so the project can be the folder itself.',
    });
  if (workspace)
    places.push({
      id: 'folder',
      label: `A new folder in ${workspace.name}`,
      detail: 'A project of its own, beside what the folder already holds.',
    });
  if (workspace && scan?.python)
    places.push({
      id: 'package',
      label: `Add to ${workspace.name} as a package`,
      detail:
        'The folder is a Python project. Its own files, such as pyproject.toml, stay as they are.',
    });
  places.push({
    id: 'elsewhere',
    label: workspace ? 'Somewhere else' : 'Choose a folder',
    detail: workspace
      ? 'A folder you choose next, outside the open one.'
      : 'No folder is open. Choose where the project goes; an empty folder holds it directly.',
  });

  return createPortal(
    <div className={styles.backdrop} onMouseDown={() => !busy && onClose()}>
      <form
        className={styles.dialog}
        role="dialog"
        aria-modal="true"
        aria-label="Generate a Python project"
        onMouseDown={(event) => event.stopPropagation()}
        onSubmit={(event) => void generate(event)}
      >
        <header className={styles.header}>
          <div>
            <h2 className={styles.title}>Generate a Python project</h2>
            <p className={styles.subtitle}>
              {title} as a package, with {contents(readme, notebook)}.
            </p>
          </div>
          <button
            type="button"
            className={styles.close}
            aria-label="Close"
            {...tip('Close', { keys: 'Esc' })}
            disabled={busy}
            onClick={onClose}
          >
            <X size={15} strokeWidth={1.8} />
          </button>
        </header>

        <div className={styles.body}>
          <div className={styles.column}>
            <fieldset className={styles.group}>
              <legend className={styles.legend}>Where</legend>
              {places.map((option) => (
                <label key={option.id} className={styles.choice}>
                  <input
                    type="radio"
                    name="place"
                    checked={place === option.id}
                    onChange={() => setPlaceChoice(option.id)}
                  />
                  <span>
                    <strong>{option.label}</strong>
                    <span className={styles.detail}>{option.detail}</span>
                  </span>
                </label>
              ))}
              {workspace && !scan ? (
                <p className={styles.detail}>Looking at {workspace.name}…</p>
              ) : null}
              {place === 'elsewhere' ? (
                <label className={styles.check}>
                  <input
                    type="checkbox"
                    checked={openAfter}
                    onChange={(event) => setOpenChoice(event.target.checked)}
                  />
                  <span>
                    Open the project when it is made
                    <span className={styles.detail}>
                      {workspace ? `It takes the place of ${workspace.name}.` : 'As the workspace.'}
                    </span>
                  </span>
                </label>
              ) : null}
            </fieldset>

            <fieldset className={styles.group}>
              <legend className={styles.legend}>Names</legend>
              {asPackage ? null : (
                <label className={styles.field}>
                  <span>Project folder</span>
                  <input
                    ref={folderInput}
                    className={styles.input}
                    value={folder}
                    spellCheck={false}
                    aria-invalid={Boolean(folderProblem)}
                    onChange={(event) => {
                      setFolderText(event.target.value);
                    }}
                  />
                  {folderProblem ? <span className={styles.problem}>{folderProblem}</span> : null}
                </label>
              )}
              <label className={styles.field}>
                <span>Python package</span>
                <input
                  className={styles.input}
                  value={pkg}
                  spellCheck={false}
                  aria-invalid={Boolean(packageProblem)}
                  onChange={(event) => setPkg(event.target.value)}
                />
                {packageProblem ? (
                  <span className={styles.problem}>{packageProblem}</span>
                ) : (
                  <span className={styles.detail}>
                    Imported as <code>{pkg}</code>; run with <code>python -m {pkg}.train</code>.
                  </span>
                )}
              </label>
              {asPackage && scan?.src ? (
                <label className={styles.field}>
                  <span>Package goes in</span>
                  <select
                    className={styles.input}
                    value={sourceDir}
                    onChange={(event) => setSourceChoice(event.target.value === 'src' ? 'src' : '')}
                  >
                    <option value="src">src/</option>
                    <option value="">the top of {workspace?.name}</option>
                  </select>
                </label>
              ) : null}
            </fieldset>

            <fieldset className={styles.group}>
              <legend className={styles.legend}>Include</legend>
              <label className={styles.check}>
                <input
                  type="checkbox"
                  checked={readme}
                  onChange={(event) => setReadme(event.target.checked)}
                />
                <span>
                  README.md
                  <span className={styles.detail}>
                    What the project holds, and the commands to set it up, train it and run it.
                  </span>
                </span>
              </label>
              <label className={styles.check}>
                <input
                  type="checkbox"
                  checked={notebook}
                  onChange={(event) => setNotebook(event.target.checked)}
                />
                <span>
                  notebooks/{packageProblem ? 'package' : pkg}.ipynb
                  <span className={styles.detail}>
                    The model a step at a time, with its own copy of the code, so it runs without
                    installing the package.
                  </span>
                </span>
              </label>
              {options.map((option) => (
                <label key={option.key} className={styles.check}>
                  <input
                    type="checkbox"
                    checked={include[option.key] !== false}
                    onChange={(event) =>
                      setInclude((current) => ({
                        ...current,
                        [option.key]: event.target.checked,
                      }))
                    }
                  />
                  <span>
                    {option.label}
                    <span className={styles.detail}>{option.detail}</span>
                  </span>
                </label>
              ))}
            </fieldset>
          </div>

          <div className={styles.preview}>
            <div className={styles.previewHead}>
              <span className={styles.legend}>Files</span>
              <span className={styles.detail}>
                {project?.value
                  ? `${project.value.files.length} files, ${formatBytes(totalSize)}`
                  : ''}
              </span>
            </div>
            <p className={styles.where}>{where}</p>
            {project?.value ? (
              <ul className={styles.tree}>
                <TreeRows nodes={fileTree(project.value.files)} depth={0} />
              </ul>
            ) : (
              <p className={styles.detail}>Fix the names to see the files.</p>
            )}
          </div>
        </div>

        <footer className={styles.footer}>
          <span className={styles.problem} role="status">
            {failure ?? clashProblem ?? project?.error ?? ''}
          </span>
          <button type="button" className={styles.secondary} disabled={busy} onClick={onClose}>
            Cancel
          </button>
          <button
            type="submit"
            className={styles.primary}
            disabled={
              Boolean(problem) ||
              !project?.value ||
              busy ||
              (Boolean(workspace) && !scan && place !== 'elsewhere')
            }
          >
            <FolderPlus size={14} strokeWidth={1.8} />
            {busy
              ? 'Writing…'
              : place === 'elsewhere'
                ? 'Choose a folder and generate'
                : 'Generate'}
          </button>
        </footer>
      </form>
    </div>,
    document.body,
  );
}
