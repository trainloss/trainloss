import {
  generateModel,
  isTrained,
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
import { useMemo, useState } from 'react';
import type { WrittenFile } from '@shared/ipc';
import { errorMessage, invoke } from '../../../lib/bridge';
import { count, formatBytes } from '../../../lib/format';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import { ExportActions } from '../ExportActions';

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
    if (!all && !isTrained(weights.origin(tensor.key))) continue;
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
export function NetworkExport({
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
  const trainedCount = weights.parameters.filter((tensor) =>
    isTrained(weights.origin(tensor.key)),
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
    <ExportActions
      code={generated.model?.code ?? null}
      error={generated.error}
      writing={writing}
      onNotebook={() => void createNotebook()}
      rows={[
        ['Class', generated.model?.className ?? '—'],
        ['PyTorch parameters', generated.model ? count(generated.model.parameters) : '—'],
      ]}
      notebook={[
        'The model code, and a check that PyTorch counts the same parameters.',
        full
          ? `Every weight the app ran with (${formatBytes(analysis.total * 4)}), ${trainedCount ? 'trained and untrained, ' : ''}so its output matches the pass.`
          : trainedCount
            ? 'The trained weights. The model is too large to save its untrained values, so the rest start from PyTorch’s initialization.'
            : `No weights file: at ${count(analysis.total)} parameters the untrained values would take ${formatBytes(analysis.total * 4)}, so the model starts from PyTorch’s initialization.`,
        input?.kind === 'tensor'
          ? 'The pass’s input as a NumPy file, run through the model.'
          : input?.kind === 'tokens'
            ? 'The pass’s sentence as word IDs, run through the model.'
            : 'The pass’s input, once it has one.',
        demo.training.kind === 'mnist'
          ? 'A training loop on MNIST, which torchvision downloads, prepared the way the paper did.'
          : demo.training.kind === 'image-folder'
            ? 'A training loop over a folder of images with one subfolder per class, such as ImageNet.'
            : demo.training.kind === 'sentence-pairs'
              ? 'A training loop over sentence pairs you supply.'
              : 'A training loop over examples you supply.',
      ]}
      where={workspace ? `notebooks/${slugOf(id)} in ${workspace.name}` : null}
    />
  );
}
