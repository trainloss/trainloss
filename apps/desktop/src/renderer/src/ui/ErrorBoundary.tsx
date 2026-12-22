import { Component, type ErrorInfo, type ReactNode } from 'react';
import { mayClose } from '../editor/actions';
import { useEditors } from '../state/editors';
import { notifyError } from '../state/notifications';
import { Button } from './Button';
import styles from './ErrorBoundary.module.css';

interface ErrorBoundaryState {
  error: Error | null;
}

/** Reloads the page. Unsaved text is kept outside the views, so it can still be saved. */
async function reload(): Promise<void> {
  if (await mayClose(useEditors.getState().tabs)) window.location.reload();
}

/** Shows the error and a way to reload, instead of an empty window, when rendering fails. */
export class ErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  override state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack);
  }

  override render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className={styles.page} role="alert">
        <h1 className={styles.title}>TrainLoss stopped because of an error</h1>
        <pre className={styles.message}>{error.message}</pre>
        <Button variant="primary" onClick={() => void reload().catch(notifyError)}>
          Reload
        </Button>
      </div>
    );
  }
}
