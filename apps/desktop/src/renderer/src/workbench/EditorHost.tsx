import { lazy, Suspense } from 'react';
import type { EditorTab } from '../state/editors';
import { EmptyState } from '../ui/EmptyState';
import { isNotebookPath } from '../views/notebook/store';

const SettingsEditor = lazy(() =>
  import('../views/settings/SettingsEditor').then((module) => ({
    default: module.SettingsEditor,
  })),
);

const ModelEditor = lazy(() =>
  import('../views/model/ModelEditor').then((module) => ({ default: module.ModelEditor })),
);

const DatasetEditor = lazy(() =>
  import('../views/dataset/DatasetEditor').then((module) => ({ default: module.DatasetEditor })),
);

const RunEditor = lazy(() =>
  import('../views/run/RunEditor').then((module) => ({ default: module.RunEditor })),
);

const NotebookEditor = lazy(() =>
  import('../views/notebook/NotebookEditor').then((module) => ({
    default: module.NotebookEditor,
  })),
);

const CodeEditor = lazy(() =>
  import('../editor/CodeEditor').then((module) => ({ default: module.CodeEditor })),
);

const PdfViewer = lazy(() =>
  import('../views/pdf/PdfViewer').then((module) => ({ default: module.PdfViewer })),
);

const DiffEditor = lazy(() =>
  import('../views/git/DiffEditor').then((module) => ({ default: module.DiffEditor })),
);

const CommitEditor = lazy(() =>
  import('../views/git/CommitEditor').then((module) => ({ default: module.CommitEditor })),
);

function isPdfPath(path: string): boolean {
  return path.toLowerCase().endsWith('.pdf');
}

/** Mounts the editor for the active tab. Inactive tabs are unmounted to free memory. */
export function EditorHost({ tab }: { tab: EditorTab }) {
  switch (tab.input.kind) {
    case 'file':
      return (
        <Suspense fallback={null}>
          {isNotebookPath(tab.input.path) ? (
            <NotebookEditor key={tab.input.path} path={tab.input.path} />
          ) : isPdfPath(tab.input.path) ? (
            <PdfViewer key={tab.input.path} path={tab.input.path} />
          ) : (
            <CodeEditor path={tab.input.path} />
          )}
        </Suspense>
      );
    case 'model':
      return (
        <Suspense fallback={null}>
          <ModelEditor key={tab.input.source} source={tab.input.source} />
        </Suspense>
      );
    case 'dataset':
      return (
        <Suspense fallback={null}>
          <DatasetEditor key={tab.input.source} source={tab.input.source} />
        </Suspense>
      );
    case 'run':
      return (
        <Suspense fallback={null}>
          <RunEditor key={tab.input.source} source={tab.input.source} />
        </Suspense>
      );
    case 'settings':
      return (
        <Suspense fallback={null}>
          <SettingsEditor />
        </Suspense>
      );
    case 'diff':
      return (
        <Suspense fallback={null}>
          <DiffEditor
            key={tab.id}
            root={tab.input.root}
            path={tab.input.path}
            staged={tab.input.staged}
            {...(tab.input.from ? { from: tab.input.from } : {})}
          />
        </Suspense>
      );
    case 'commit':
      return (
        <Suspense fallback={null}>
          <CommitEditor key={tab.id} root={tab.input.root} sha={tab.input.sha} />
        </Suspense>
      );
    default:
      return <EmptyState message={`${tab.title} cannot be displayed`} />;
  }
}
