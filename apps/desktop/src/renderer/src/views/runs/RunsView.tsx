import { Download, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { runName, type RunEntry } from '@shared/runs';
import { chooseTarget } from '../../editor/targets';
import { invoke } from '../../lib/bridge';
import { relativeTo } from '../../lib/paths';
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

export function RunsView() {
  const workspace = useWorkspace((state) => state.workspace);
  const [runs, setRuns] = useState<RunEntry[] | null>(null);

  const refresh = useCallback(() => {
    invoke('runs:scan').then(setRuns).catch(notifyError);
  }, []);

  useEffect(refresh, [refresh, workspace]);

  return (
    <SideView
      actions={
        <>
          <IconButton
            label="Fetch runs from a target"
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
