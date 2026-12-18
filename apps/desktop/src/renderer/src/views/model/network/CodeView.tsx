import {
  generateModel,
  notebookJson,
  npyBytes,
  safetensorsBytes,
  type GeneratedModel,
  type NamedTensor,
  type NetworkAnalysis,
  type NetworkDemo,
  type NetworkSpec,
  type NetworkWeights,
  type OutputKind,
  type PassInput,
} from '@trainloss/models';
import { Copy, FileCode2, FolderOpen } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { WrittenFile } from '@shared/ipc';
import { errorMessage, invoke } from '../../../lib/bridge';
import { count, formatBytes } from '../../../lib/format';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import styles from './Code.module.css';

/** Models up to this many parameters save every tensor, so the notebook matches the app. */
const FULL_WEIGHTS_LIMIT = 10_000_000;

export function outputKind(spec: NetworkSpec): OutputKind {
  const last = spec.layers[spec.layers.length - 1];
  if (last?.kind !== 'dense') return 'other';
  switch (last.activation) {
    case 'rbf':
      return 'distances';
    case 'softmax':
    case undefined:
    case 'linear':
      return 'logits';
    case 'tanh':
    case 'scaled-tanh':
      return 'tanh';
    case 'threshold':
      return 'threshold';
    default:
      return 'other';
  }
}

function countNote(generated: GeneratedModel): string | null {
  const difference = generated.parameters - generated.analyzedParameters;
  if (!difference) return null;
  return `PyTorch counts ${count(Math.abs(difference))} ${difference > 0 ? 'more' : 'fewer'} parameters than the app’s breakdown (${count(generated.parameters)} against ${count(generated.analyzedParameters)}). PyTorch’s recurrent layers keep a second bias vector for each gate, which adds the same amount to every sum, so the outputs are the same.`;
}

/** The weights to save: every tensor for small models, trained ones for large models. */
function weightsToSave(
  weights: NetworkWeights,
  total: number,
): { tensors: Map<string, NamedTensor>; all: boolean } {
  const all = total <= FULL_WEIGHTS_LIMIT;
  const tensors = new Map<string, NamedTensor>();
  for (const tensor of weights.parameters) {
    if (!all && weights.origin(tensor.key) !== 'trained') continue;
    tensors.set(tensor.key, { shape: tensor.shape, values: weights.values(tensor.key) });
  }
  return { tensors, all };
}

function slugOf(text: string): string {
  return (
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'model'
  );
}

interface Props {
  id: string;
  title: string;
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  demo: NetworkDemo;
  weights: NetworkWeights;
  input: PassInput | null;
  changes: string[];
  ablationLines: string[];
  ablations: Parameters<typeof generateModel>[1]['ablations'];
}

/** The model as PyTorch code, and a notebook to train or test it outside the app. */
export function CodeView({
  id,
  title,
  spec,
  analysis,
  demo,
  weights,
  input,
  changes,
  ablationLines,
  ablations,
}: Props) {
  const workspace = useWorkspace((state) => state.workspace);
  const [writing, setWriting] = useState(false);
  const generated = useMemo(() => {
    try {
      return { model: generateModel(spec, { title, ablations }, analysis), error: null };
    } catch (error) {
      return { model: null, error: errorMessage(error) };
    }
  }, [spec, title, ablations, analysis]);
  const full = analysis.total <= FULL_WEIGHTS_LIMIT;
  const trainedCount = weights.parameters.filter(
    (tensor) => weights.origin(tensor.key) === 'trained',
  ).length;

  const createNotebook = async () => {
    const model = generated.model;
    if (!model || !workspace) return;
    setWriting(true);
    try {
      const separator = workspace.root.includes('\\') ? '\\' : '/';
      const base = slugOf(id);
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
      const files: WrittenFile[] = [];
      const saved = weightsToSave(weights, analysis.total);
      const weightsFile = saved.tensors.size ? `${base}.safetensors` : null;
      if (weightsFile) {
        files.push({
          path: `${folder}${separator}${weightsFile}`,
          bytes: safetensorsBytes(saved.tensors),
        });
      }
      let inputFile: string | null = null;
      if (input?.kind === 'tensor') {
        inputFile = `${base}-input.npy`;
        files.push({
          path: `${folder}${separator}${inputFile}`,
          bytes: npyBytes(input.tensor.shape, input.tensor.data),
        });
      }
      const notebook = notebookJson({
        title: changes.length || ablationLines.length ? `${title}, edited` : title,
        generated: model,
        changes,
        ablations: ablationLines,
        weightsFile,
        allWeights: saved.all && Boolean(weightsFile),
        inputFile,
        tokens:
          input?.kind === 'tokens'
            ? input.sequences.map((sequence) => ({ ids: sequence.ids, labels: sequence.labels }))
            : null,
        labels: demo.labels,
        output: outputKind(spec),
        training: demo.training,
        countNote: countNote(model),
      });
      const notebookPath = `${folder}${separator}${base}.ipynb`;
      files.push({ path: notebookPath, text: notebook });
      await invoke('fs:writeFiles', files);
      useEditors.getState().open({ kind: 'file', path: notebookPath });
      notify(`Created notebooks${separator}${folderName}${separator}${base}.ipynb`);
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      setWriting(false);
    }
  };

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div>
          <h2>Code</h2>
          <p>
            PyTorch code for the model as it stands, with every edit and ablation from the Edit tab.
            Layer names match the app, so the weights load by name.
          </p>
        </div>
        <div className={styles.actions}>
          <button
            type="button"
            className={styles.secondary}
            disabled={!generated.model}
            onClick={() => {
              if (!generated.model) return;
              invoke('clipboard:write', generated.model.code).then(
                () => notify('Copied the model code'),
                (error: unknown) => notify(errorMessage(error), 'error'),
              );
            }}
          >
            <Copy size={14} strokeWidth={1.8} />
            Copy code
          </button>
          {workspace ? (
            <button
              type="button"
              className={styles.primary}
              disabled={!generated.model || writing}
              onClick={() => void createNotebook()}
            >
              <FileCode2 size={14} strokeWidth={1.8} />
              {writing ? 'Creating…' : 'Create notebook'}
            </button>
          ) : (
            <button
              type="button"
              className={styles.primary}
              onClick={() =>
                useWorkspace
                  .getState()
                  .open()
                  .catch((error: unknown) => notify(errorMessage(error), 'error'))
              }
            >
              <FolderOpen size={14} strokeWidth={1.8} />
              Open a folder for notebooks
            </button>
          )}
        </div>
      </header>

      {generated.error ? <p className={styles.error}>{generated.error}</p> : null}

      <section className={styles.facts}>
        <div>
          <span>Class</span>
          <strong>{generated.model?.className ?? '—'}</strong>
        </div>
        <div>
          <span>PyTorch parameters</span>
          <strong>{generated.model ? count(generated.model.parameters) : '—'}</strong>
        </div>
        <div>
          <span>Changes</span>
          <strong>{changes.length}</strong>
        </div>
        <div>
          <span>Ablations</span>
          <strong>{ablationLines.length}</strong>
        </div>
      </section>

      <section className={styles.notebook}>
        <h3>The notebook</h3>
        <ol>
          <li>The model code below, and a check that PyTorch counts the same parameters.</li>
          <li>
            {full
              ? `Every weight the app ran with (${formatBytes(analysis.total * 4)}), ${trainedCount ? 'trained and untrained, ' : ''}so the notebook’s output matches the Pass tab.`
              : trainedCount
                ? 'The trained weights. The model is too large to save its untrained values, so the rest start from PyTorch’s initialization.'
                : `No weights file: at ${count(analysis.total)} parameters the untrained values would take ${formatBytes(analysis.total * 4)}, so the model starts from PyTorch’s initialization.`}
          </li>
          <li>
            {input?.kind === 'tensor'
              ? 'The input from the Pass tab as a NumPy file, run through the model.'
              : input?.kind === 'tokens'
                ? 'The sentence from the Pass tab as word IDs, run through the model.'
                : 'The input from the Pass tab, once it has one.'}
          </li>
          <li>
            {demo.training.kind === 'mnist'
              ? 'A training loop on MNIST, which torchvision downloads, prepared the way the paper did.'
              : demo.training.kind === 'image-folder'
                ? 'A training loop over a folder of images with one subfolder per class, such as ImageNet.'
                : demo.training.kind === 'sentence-pairs'
                  ? 'A training loop over sentence pairs you supply.'
                  : 'A training loop over examples you supply.'}
          </li>
        </ol>
        {workspace ? (
          <p className={styles.where}>
            Saved to notebooks/{slugOf(id)} in {workspace.name}, and opened in a tab.
          </p>
        ) : null}
      </section>

      {changes.length || ablationLines.length ? (
        <ul className={styles.changes}>
          {changes.map((line) => (
            <li key={line}>{line}</li>
          ))}
          {ablationLines.map((line) => (
            <li key={line} data-ablation>
              {line}
            </li>
          ))}
        </ul>
      ) : null}

      {generated.model ? (
        <pre className={styles.code}>
          <code>{generated.model.code}</code>
        </pre>
      ) : null}
    </div>
  );
}
