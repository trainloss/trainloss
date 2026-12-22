import { findModels, notebookCode } from '@trainloss/models';
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { parseNotebookModelSource } from '@shared/models';
import { errorMessage, invoke } from '../../lib/bridge';
import { EmptyState } from '../../ui/EmptyState';
import { useNotebooks } from '../notebook/store';
import { cellsCode } from './ModelBanner';
import { NetworkWorkbench, type WorkbenchModel } from './network/NetworkWorkbench';

function basename(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

/** A model class from a notebook or Python file, in the same views as the built-in networks. */
export function NotebookModelEditor({ source }: { source: string }) {
  const parsed = parseNotebookModelSource(source);
  const path = parsed?.path ?? '';
  const className = parsed?.className ?? '';
  const openCells = useNotebooks((state) => state.open[path]?.notebook.cells);
  const [disk, setDisk] = useState<{
    path: string;
    text: string | null;
    error: string | null;
  } | null>(null);

  useEffect(() => {
    if (!path || openCells) return;
    let cancelled = false;
    invoke('fs:read', path).then(
      (content) => !cancelled && setDisk({ path, text: content.text, error: null }),
      (error: unknown) => !cancelled && setDisk({ path, text: null, error: errorMessage(error) }),
    );
    return () => {
      cancelled = true;
    };
  }, [path, openCells]);

  // An open notebook is read from its cells, so unsaved edits show up.
  const code = useMemo(() => {
    if (openCells) return cellsCode(openCells);
    if (disk?.path !== path || disk.text === null) return null;
    try {
      return path.toLowerCase().endsWith('.ipynb') ? notebookCode(disk.text) : disk.text;
    } catch {
      return null;
    }
  }, [openCells, disk, path]);
  const deferred = useDeferredValue(code);

  const found = useMemo(() => {
    if (deferred === null) return null;
    return (
      findModels(deferred).find(
        (model) => model.kind === 'network' && model.className === className,
      ) ?? null
    );
  }, [deferred, className]);

  const specKey = found?.kind === 'network' && found.spec ? JSON.stringify(found.spec) : null;
  const notes = found?.kind === 'network' ? found.notes.join(' ') : '';
  const model = useMemo((): WorkbenchModel | null => {
    if (!specKey) return null;
    return {
      source,
      id: `notebook-${className.toLowerCase()}`,
      name: className,
      spec: JSON.parse(specKey) as WorkbenchModel['spec'],
      facts: [
        ['Defined in', basename(path)],
        ['Class', className],
      ],
      about: [],
      note: notes
        ? `Read from the code without running it. ${notes}`
        : 'Read from the code without running it.',
      papers: false,
    };
  }, [specKey, source, className, path, notes]);

  if (!parsed) return <EmptyState message="Not a notebook model" />;
  if (disk?.error && !openCells) return <EmptyState message={disk.error} />;
  if (deferred === null) return <EmptyState message={`Reading ${basename(path)}`} />;
  if (!found || found.kind !== 'network')
    return <EmptyState message={`${basename(path)} no longer defines ${className}`} />;
  if (found.error || !model) {
    return (
      <EmptyState
        message={`${className}’s layers do not fit together yet: ${found.error ?? 'no layers were read'}. ${found.notes.join(' ')}`}
      />
    );
  }
  return <NetworkWorkbench model={model} />;
}
