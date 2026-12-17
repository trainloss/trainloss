import type { EditorTab } from '../state/editors';
import { EmptyState } from '../ui/EmptyState';

/** Mounts the editor for the active tab. Inactive tabs are unmounted to free memory. */
export function EditorHost({ tab }: { tab: EditorTab }) {
  switch (tab.input.kind) {
    default:
      return <EmptyState message={`${tab.title} cannot be displayed`} />;
  }
}
