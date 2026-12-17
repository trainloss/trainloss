import { lazy, Suspense } from 'react';
import type { EditorTab } from '../state/editors';
import { EmptyState } from '../ui/EmptyState';

const CodeEditor = lazy(() =>
  import('../editor/CodeEditor').then((module) => ({ default: module.CodeEditor })),
);

/** Mounts the editor for the active tab. Inactive tabs are unmounted to free memory. */
export function EditorHost({ tab }: { tab: EditorTab }) {
  switch (tab.input.kind) {
    case 'file':
      return (
        <Suspense fallback={null}>
          <CodeEditor path={tab.input.path} />
        </Suspense>
      );
    default:
      return <EmptyState message={`${tab.title} cannot be displayed`} />;
  }
}
