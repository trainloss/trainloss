import { lazy, Suspense } from 'react';
import { parsePaperKey } from '@shared/papers';
import { basename } from '../lib/paths';
import type { EditorTab } from '../state/editors';
import { TabContext } from '../state/tab-memory';
import { EmptyState } from '../ui/EmptyState';
import { isNotebookPath } from '../views/notebook/store';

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

const SearchView = lazy(() =>
  import('../views/search/SearchView').then((module) => ({ default: module.SearchView })),
);

function isPdfPath(path: string): boolean {
  return path.toLowerCase().endsWith('.pdf');
}

/**
 * Mounts the editor for the active tab. Inactive tabs are unmounted to free memory, and
 * their views keep what they come back to in the tab's memory.
 */
export function EditorHost({ tab }: { tab: EditorTab }) {
  return (
    <TabContext value={tab.id}>
      <Editor tab={tab} />
    </TabContext>
  );
}

function Editor({ tab }: { tab: EditorTab }) {
  switch (tab.input.kind) {
    case 'file':
      return (
        <Suspense fallback={null}>
          {isNotebookPath(tab.input.path) ? (
            <NotebookEditor key={tab.input.path} path={tab.input.path} />
          ) : isPdfPath(tab.input.path) ? (
            <PdfViewer
              key={tab.input.path}
              source={{ kind: 'file', path: tab.input.path }}
              title={basename(tab.input.path)}
            />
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
    case 'paper': {
      const ref = parsePaperKey(tab.input.key);
      if (!ref) return <EmptyState message={`${tab.title} cannot be displayed`} />;
      return (
        <Suspense fallback={null}>
          <PdfViewer key={tab.id} source={{ kind: 'paper', ref }} title={tab.input.title} />
        </Suspense>
      );
    }
    case 'search':
      return (
        <Suspense fallback={null}>
          <SearchView />
        </Suspense>
      );
    default:
      return <EmptyState message={`${tab.title} cannot be displayed`} />;
  }
}
