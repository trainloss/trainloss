import {
  transformerCode,
  transformerNotebookJson,
  type TransformerCodePlan,
} from '@trainloss/models';
import { useMemo, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage, invoke } from '../../../lib/bridge';
import type { TransformerAblations } from '../../../state/model-edits';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import { ExportActions } from '../ExportActions';
import { engineSource } from '../weights';

function slugOf(text: string): string {
  return (
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'model'
  );
}

interface Props {
  info: ModelInfo | null;
  title: string;
  /** Hub repository from the source, used before the model's files are read. */
  repo: string | null;
  causal: boolean;
  overrides: Record<string, unknown>;
  ablations: TransformerAblations;
  text: string;
  changes: string[];
  ablationLines: string[];
}

/** A transformer as Hugging Face code, with the panel's changes and ablations. */
export function TransformerExport({
  info,
  title,
  repo,
  causal,
  overrides,
  ablations,
  text,
  changes,
  ablationLines,
}: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [writing, setWriting] = useState(false);
  const source = info ? engineSource(info) : null;
  const reference = source ? (source.kind === 'hub' ? source.repo : source.path) : repo;
  const revision = source?.kind === 'hub' && source.revision !== 'main' ? source.revision : null;

  const plan = useMemo((): TransformerCodePlan | null => {
    if (!reference) return null;
    return {
      title: changes.length || ablationLines.length ? `${title}, edited` : title,
      reference,
      revision,
      overrides,
      ablations,
      text,
      causal,
      changes,
      ablationLines,
    };
  }, [reference, revision, title, overrides, ablations, text, causal, changes, ablationLines]);
  const code = useMemo(() => (plan ? transformerCode(plan) : ''), [plan]);

  const createNotebook = async () => {
    if (!plan || !workspace) return;
    setWriting(true);
    try {
      const separator = workspace.root.includes('\\') ? '\\' : '/';
      const base = slugOf(title);
      let folderName = base;
      try {
        const existing = new Set(
          (await invoke('fs:list', `${workspace.root}${separator}notebooks`)).map(
            (entry) => entry.name,
          ),
        );
        for (let n = 2; existing.has(folderName); n += 1) folderName = `${base}-${n}`;
      } catch {
        // No notebooks folder yet.
      }
      const folder = `${workspace.root}${separator}notebooks${separator}${folderName}`;
      const notebookPath = `${folder}${separator}${base}.ipynb`;
      await invoke('fs:writeFiles', [
        { path: notebookPath, text: transformerNotebookJson(plan) },
        ...(causal ? [{ path: `${folder}${separator}train.txt`, text: `${text.trim()}\n` }] : []),
      ]);
      useEditors.getState().open({ kind: 'file', path: notebookPath });
      notify(`Created notebooks${separator}${folderName}${separator}${base}.ipynb`);
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      setWriting(false);
    }
  };

  const edited = Object.keys(overrides).length > 0;
  return (
    <ExportActions
      code={code || null}
      error={null}
      writing={writing}
      onNotebook={() => void createNotebook()}
      rows={[
        ['Loads', reference ?? 'Reading the model…'],
        ['Weights', edited ? 'Checkpoint, carried over' : 'Checkpoint'],
      ]}
      notebook={[
        edited
          ? 'Builds the model with your changed settings and starts it from the checkpoint’s trained weights, as the app does.'
          : 'Loads the checkpoint and its tokenizer.',
        ...(ablationLines.length
          ? ['Adds hooks that skip layers and switch off heads, as in the app.']
          : []),
        'Runs the text from the pass and prints the most likely next tokens.',
        ...(causal
          ? [
              'Writes on from the text, one token at a time.',
              'A training loop over train.txt, saved next to it with the pass’s text; put your own lines in.',
            ]
          : []),
      ]}
      where={workspace ? `notebooks/${slugOf(title)} in ${workspace.name}` : null}
    />
  );
}
