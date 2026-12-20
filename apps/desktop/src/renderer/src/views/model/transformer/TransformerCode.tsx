import {
  projectFolderName,
  sampleProjectNames,
  transformerNotebookJson,
  transformerProject,
  type TransformerCodePlan,
} from '@trainloss/models';
import { useCallback, useMemo, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage, invoke } from '../../../lib/bridge';
import type { TransformerAblations } from '../../../state/model-edits';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import { ExportActions } from '../ExportActions';
import { GenerateProject, type ProjectChoices } from '../project/GenerateProject';
import { engineSource } from '../weights';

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

/** A transformer as a Hugging Face project or notebook, with the panel's changes and ablations. */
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
  const [choosing, setChoosing] = useState(false);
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

  const build = useCallback(
    (choices: ProjectChoices) => {
      if (!plan) throw new Error('The model has not been read yet');
      return transformerProject({
        folder: choices.folder,
        package: choices.package,
        layout: choices.layout,
        readme: choices.readme,
        notebook: choices.notebook,
        code: plan,
      });
    },
    [plan],
  );

  const createNotebook = async () => {
    if (!plan || !workspace) return;
    setWriting(true);
    try {
      const separator = workspace.root.includes('\\') ? '\\' : '/';
      const base = projectFolderName(title);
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
  const names = sampleProjectNames(title, changes.length > 0 || ablationLines.length > 0);
  return (
    <>
      <ExportActions
        ready={Boolean(plan)}
        error={null}
        writing={writing}
        onProject={() => setChoosing(true)}
        onNotebook={() => void createNotebook()}
        rows={[
          ['Loads', reference ?? 'Reading the model…'],
          ['Weights', edited ? 'Checkpoint, carried over' : 'Checkpoint'],
        ]}
        project={[
          edited
            ? 'A loader that builds the model with your changed settings and starts it from the checkpoint’s trained weights, with the same code the app runs.'
            : 'A loader for the checkpoint and its tokenizer.',
          'Hooks that skip layers and switch off heads, set from a list in the config.',
          `A training script for your own text, ${causal ? 'predicting each next token' : 'filling in hidden tokens'}, with a warmup and cosine schedule; each run logs its metrics for the Runs view.`,
          causal
            ? 'A script that prints the most likely next tokens for a text, then continues it.'
            : 'A script that prints the vectors the model gives a text.',
          'Tests that run without downloading the model, and a README with the commands.',
          'A notebook that goes through the model a step at a time.',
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
        where={workspace ? `notebooks/${projectFolderName(title)} in ${workspace.name}` : null}
      />
      {choosing && plan ? (
        <GenerateProject
          title={plan.title}
          defaultFolder={names.folder}
          defaultPackage={names.package}
          options={[]}
          build={build}
          onClose={() => setChoosing(false)}
        />
      ) : null}
    </>
  );
}
