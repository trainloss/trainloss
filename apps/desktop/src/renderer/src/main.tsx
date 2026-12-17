import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { registerBuiltinCommands } from './commands/builtin';
import { initDocuments } from './editor/documents';
import { initSettings } from './state/settings';
import { initTree } from './state/tree';
import { initWorkspace } from './state/workspace';
import './styles/tokens.css';
import './styles/base.css';

registerBuiltinCommands();
initDocuments();
void initSettings();
void initWorkspace().then(initTree);

const root = document.getElementById('root');
if (!root) throw new Error('Missing #root element');

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
