import { Download, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { isRunPath, runName, type RunEntry } from '@shared/runs';
import { chooseTarget } from '../../editor/targets';
import { invoke, subscribe } from '../../lib/bridge';
import { isWithin, relativeTo } from '../../lib/paths';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';
import { useWorkspace } from '../../state/workspace';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import { Item, Section, SideView } from '../../ui/SideList';

const FORMAT_LABELS: Record<RunEntry['format'], string> = {
  jsonl: 'JSON Lines',
  csv: 'CSV',
  trainer: 'Trainer',
};

/** Looks for new and removed runs at most this often while files change. */
const FOLLOW_MS = 1000;

/** Whether the files that changed include a run that is not listed, or one that is gone. */
async function runsChanged(paths: string[], runs: RunEntry[]): Promise<boolean> {
  const listed = (path: string) => runs.some((run) => isWithin(run.path, path));
  if (paths.some((path) => isRunPath(path) && !listed(path))) return true;
  const touched = runs.filter((run) => paths.some((path) => isWithin(path, run.path)));
  const there = await invoke(
    'fs:exists',
    touched.map((run) => run.path),
  );
  return there.includes(false);
}

export function RunsView() {
  const workspace = useWorkspace((state) => state.workspace);
  const [runs, setRuns] = useState<RunEntry[] | null>(null);

  const refresh = useCallback(() => {
    invoke('runs:scan').then(setRuns).catch(notifyError);
  }, []);

  useEffect(refresh, [refresh, workspace]);

  // Training started from the terminal adds runs while the view is open.
  useEffect(() => {
    if (!runs) return;
    const changed = new Set<string>();
    let timer: ReturnType<typeof setTimeout> | null = null;
    const unsubscribe = subscribe('fs:changed', ({ paths }) => {
      for (const path of paths) changed.add(path);
      timer ??= setTimeout(() => {
        timer = null;
        const batch = [...changed];
        changed.clear();
        runsChanged(batch, runs)
          .then((stale) => stale && refresh())
          .catch(notifyError);
      }, FOLLOW_MS);
    });
    return () => {
      unsubscribe();
      if (timer) clearTimeout(timer);
    };
  }, [refresh, runs]);

  return (
    <SideView
      actions={
        <>
          <IconButton
            label="Fetch runs"
            size="sm"
            disabled={!workspace}
            onClick={() => void chooseTarget()}
          >
            <Download size={13} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Refresh" size="sm" onClick={refresh}>
            <RefreshCw size={13} strokeWidth={1.8} />
          </IconButton>
        </>
      }
    >
      {!workspace ? <EmptyState message="No folder open" /> : null}
      {workspace && runs && !runs.length ? <EmptyState message="No runs" /> : null}
      {workspace && runs?.length ? (
        <Section title="In this folder">
          {runs.map((run) => (
            <Item
              key={run.path}
              name={runName(run.path)}
              detail={FORMAT_LABELS[run.format]}
              title={relativeTo(workspace.root, run.path) || run.path}
              onOpen={() => useEditors.getState().open({ kind: 'run', source: run.path })}
            />
          ))}
        </Section>
      ) : null}
    </SideView>
  );
}
