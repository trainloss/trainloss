import { requestClose, requestCloseOthers, saveActiveEditor } from '../editor/actions';
import { activePythonFile, runPythonFile } from '../editor/run';
import { invoke } from '../lib/bridge';
import { useEditors } from '../state/editors';
import { useEngine } from '../state/engine';
import { commitFromBox, pullWith, readyOverview, runGit, useGit } from '../state/git';
import { useLayout } from '../state/layout';
import { notifyError } from '../state/notifications';
import { useOutput } from '../state/output';
import { useWorkspace } from '../state/workspace';
import { openSearch } from '../views/search/store';
import { openSettings } from '../views/settings/section';
import { usePalette } from './palette';
import { registerCommands } from './registry';

function cycleTab(step: 1 | -1) {
  const { tabs, activeId, activate } = useEditors.getState();
  if (tabs.length < 2) return;
  const index = tabs.findIndex((tab) => tab.id === activeId);
  const next = tabs[(index + step + tabs.length) % tabs.length];
  if (next) activate(next.id);
}

export function registerBuiltinCommands(): () => void {
  const layout = useLayout.getState;
  const editors = useEditors.getState;

  return registerCommands([
    {
      id: 'workbench.showCommands',
      title: 'Show all commands',
      keybinding: 'Mod+Shift+P',
      hidden: true,
      run: () => usePalette.getState().show(),
    },
    {
      id: 'search.open',
      title: 'Search models, datasets and papers',
      keybinding: 'Mod+K',
      run: () => openSearch(),
    },
    {
      id: 'workbench.openSettings',
      title: 'Open settings',
      category: 'Preferences',
      keybinding: 'Mod+,',
      run: () => openSettings(),
    },
    {
      id: 'workspace.openFolder',
      title: 'Open folder',
      category: 'File',
      keybinding: 'Mod+O',
      run: () => useWorkspace.getState().open().catch(notifyError),
    },
    {
      id: 'workspace.newProject',
      title: 'New project from template',
      category: 'File',
      run: () => import('../views/explorer/newProject').then(({ newProject }) => newProject()),
    },
    {
      id: 'file.save',
      title: 'Save',
      category: 'File',
      keybinding: 'Mod+S',
      // A file deleted elsewhere can be saved back as it is.
      enabled: () =>
        editors().tabs.some(
          (tab) => tab.id === editors().activeId && (tab.dirty || Boolean(tab.missing)),
        ),
      run: () => saveActiveEditor(),
    },
    {
      id: 'python.runFile',
      title: 'Run Python file in terminal',
      category: 'Python',
      enabled: () => activePythonFile() !== null,
      run: () => {
        const path = activePythonFile();
        if (path) void runPythonFile(path);
      },
    },
    {
      id: 'workspace.closeFolder',
      title: 'Close folder',
      category: 'File',
      enabled: () => useWorkspace.getState().workspace !== null,
      run: () => useWorkspace.getState().close().catch(notifyError),
    },
    {
      id: 'workbench.toggleSideBar',
      title: 'Toggle side bar',
      category: 'View',
      keybinding: 'Mod+B',
      run: () => layout().toggleSide(),
    },
    {
      id: 'workbench.togglePanel',
      title: 'Toggle panel',
      category: 'View',
      keybinding: 'Mod+J',
      run: () => layout().togglePanel(),
    },
    {
      id: 'workbench.toggleAgent',
      title: 'Toggle agent',
      category: 'View',
      keybinding: 'Mod+Shift+A',
      run: () => layout().toggleAgent(),
    },
    {
      id: 'view.git',
      title: 'Show source control',
      category: 'View',
      keybinding: 'Mod+Shift+G',
      run: () => layout().showSideView('git'),
    },
    {
      id: 'git.commit',
      title: 'Commit',
      category: 'Git',
      enabled: () => Boolean(readyOverview() && useGit.getState().message.trim()),
      run: () => commitFromBox(),
    },
    {
      id: 'git.pull',
      title: 'Pull',
      category: 'Git',
      enabled: () => Boolean(readyOverview()?.upstream),
      run: () => {
        layout().showSideView('git');
        return pullWith(null);
      },
    },
    {
      id: 'git.push',
      title: 'Push',
      category: 'Git',
      enabled: () => Boolean(readyOverview()?.remotes.length),
      run: () => runGit('Pushing', () => invoke('git:push')),
    },
    {
      id: 'git.fetch',
      title: 'Fetch',
      category: 'Git',
      enabled: () => Boolean(readyOverview()?.remotes.length),
      run: () => runGit('Fetching', () => invoke('git:fetch')),
    },
    {
      id: 'git.init',
      title: 'Create repository',
      category: 'Git',
      enabled: () => useGit.getState().overview?.state === 'no-repo',
      run: () => runGit('Creating', () => invoke('git:init')),
    },
    {
      id: 'view.explorer',
      title: 'Show explorer',
      category: 'View',
      keybinding: 'Mod+Shift+E',
      run: () => layout().showSideView('explorer'),
    },
    {
      id: 'view.models',
      title: 'Show models',
      category: 'View',
      keybinding: 'Mod+Shift+M',
      run: () => layout().showSideView('models'),
    },
    {
      id: 'view.datasets',
      title: 'Show datasets',
      category: 'View',
      run: () => layout().showSideView('datasets'),
    },
    {
      id: 'view.runs',
      title: 'Show runs',
      category: 'View',
      run: () => layout().showSideView('runs'),
    },
    {
      id: 'view.terminal',
      title: 'Show terminal',
      category: 'View',
      keybinding: 'Ctrl+`',
      run: () => layout().showPanel('terminal'),
    },
    {
      id: 'view.output',
      title: 'Show output',
      category: 'View',
      run: () => layout().showPanel('output'),
    },
    {
      id: 'engine.restart',
      title: 'Restart engine',
      category: 'Engine',
      run: async () => {
        await invoke('engine:restart');
      },
    },
    {
      id: 'engine.stop',
      title: 'Stop engine',
      category: 'Engine',
      enabled: () => useEngine.getState().state === 'running',
      run: () => invoke('engine:stop'),
    },
    {
      id: 'output.clear',
      title: 'Clear output',
      category: 'View',
      run: () => useOutput.getState().clear(),
    },
    {
      id: 'editor.close',
      title: 'Close editor',
      category: 'View',
      keybinding: 'Mod+W',
      enabled: () => editors().activeId !== null,
      run: () => {
        const { activeId } = editors();
        if (activeId) void requestClose(activeId);
      },
    },
    {
      id: 'editor.closeOthers',
      title: 'Close other editors',
      category: 'View',
      enabled: () => editors().tabs.length > 1,
      run: () => {
        const { activeId } = editors();
        if (activeId) void requestCloseOthers(activeId);
      },
    },
    {
      id: 'editor.next',
      title: 'Open next editor',
      category: 'View',
      keybinding: 'Ctrl+Tab',
      run: () => cycleTab(1),
    },
    {
      id: 'editor.previous',
      title: 'Open previous editor',
      category: 'View',
      keybinding: 'Ctrl+Shift+Tab',
      run: () => cycleTab(-1),
    },
  ]);
}
