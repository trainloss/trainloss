import { cp, mkdir, readdir, readFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { app, BrowserWindow, dialog } from 'electron';
import type { ProjectTemplate } from '@shared/ipc';
import { openFolder } from './workspace';

interface TemplateMeta {
  name: string;
  /** A file to open once the project is created. */
  open?: string;
}

/** Files of a template folder that are not copied into projects. */
const SKIPPED = new Set(['template.json', '__pycache__']);

function templatesRoot(): string {
  return app.isPackaged
    ? join(process.resourcesPath, 'templates')
    : join(__dirname, '../../../../templates');
}

async function readMeta(id: string): Promise<TemplateMeta | null> {
  try {
    const meta = JSON.parse(await readFile(join(templatesRoot(), id, 'template.json'), 'utf8'));
    return typeof meta?.name === 'string' ? meta : null;
  } catch {
    return null;
  }
}

export async function listTemplates(): Promise<ProjectTemplate[]> {
  let entries;
  try {
    entries = await readdir(templatesRoot(), { withFileTypes: true });
  } catch {
    return [];
  }
  const templates: ProjectTemplate[] = [];
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const meta = await readMeta(entry.name);
    if (meta) templates.push({ id: entry.name, name: meta.name });
  }
  return templates.sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * Copies a template into an empty folder the user chooses and opens it. Returns null
 * when the user cancels, or stays in the folder that is open.
 */
export async function createFromTemplate(
  id: unknown,
): Promise<{ root: string; open: string | null } | null> {
  // Ids are folder names; anything that could leave the templates folder is refused.
  const meta = typeof id === 'string' && !/[\\/.]/.test(id) ? await readMeta(id) : null;
  if (!meta) throw new Error('Unknown template');
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions = {
    title: 'Choose an empty folder for the project',
    properties: ['openDirectory', 'createDirectory', 'promptToCreate'],
  };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  const [folder] = result.filePaths;
  if (result.canceled || !folder) return null;
  await mkdir(folder, { recursive: true });
  if ((await readdir(folder)).length > 0) {
    throw new Error(`${basename(folder)} is not empty. Choose an empty folder.`);
  }
  await cp(join(templatesRoot(), id as string), folder, {
    recursive: true,
    filter: (source) => !SKIPPED.has(basename(source)),
  });
  const workspace = await openFolder(folder);
  if (!workspace) return null;
  return { root: workspace.root, open: meta.open ? join(workspace.root, meta.open) : null };
}
