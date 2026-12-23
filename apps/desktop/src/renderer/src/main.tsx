import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { registerBuiltinCommands } from './commands/builtin';
import { reportUnsaved } from './editor/actions';
import { initDocuments } from './editor/documents';
import { initDownloads } from './state/downloads';
import { initEngine } from './state/engine';
import { initConnections } from './state/connections';
import { initGit } from './state/git';
import { initNotebooks } from './views/notebook/store';
import { initOutput } from './state/output';
import { initSettings } from './state/settings';
import { initTree } from './state/tree';
import { initWorkspace } from './state/workspace';
import { ErrorBoundary } from './ui/ErrorBoundary';
import './styles/tokens.css';
import './styles/base.css';

registerBuiltinCommands();
initDocuments();
reportUnsaved();
initNotebooks();
void initSettings();
void initOutput();
void initEngine();
void initWorkspace().then(initTree);
initGit();
initConnections();
initDownloads();

const root = document.getElementById('root');
if (!root) throw new Error('Missing #root element');

createRoot(root).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>,
);
