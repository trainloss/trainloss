import {
  generateModel,
  isTrained,
  networkProject,
  notebookJson,
  npyBytes,
  projectFolderName,
  sampleProjectNames,
  safetensorsBytes,
  type GeneratedModel,
  type NamedTensor,
  type NetworkAnalysis,
  type NetworkDemo,
  type NetworkProjectPlan,
  type NetworkSpec,
  type NetworkWeights,
  type OutputKind,
  type PassInput,
} from '@trainloss/models';
import { useCallback, useMemo, useState } from 'react';
import type { WrittenFile } from '@shared/ipc';
import { errorMessage, invoke } from '../../../lib/bridge';
import { count, formatBytes } from '../../../lib/format';
import { useEditors } from '../../../state/editors';
import { notify } from '../../../state/notifications';
import { useWorkspace } from '../../../state/workspace';
import { ExportActions } from '../ExportActions';
import {
  GenerateProject,
  type IncludeOption,
  type ProjectChoices,
} from '../project/GenerateProject';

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

/** The pass's sentences as typed: the source unreversed, the target without its start. */
function sentencesOf(input: PassInput, reverseSource: boolean): string[] {
  if (input.kind !== 'tokens') return [];
  return input.sequences.map((sequence, index) => {
    if (index === 0)
      return (reverseSource ? sequence.labels.slice().reverse() : sequence.labels).join(' ');
    return sequence.labels.filter((label, at) => !(at === 0 && label === '<s>')).join(' ');
  });
}

/** The files a project carries from the app, made once when the dialog opens. */
interface ProjectAssets {
  weights: NetworkProjectPlan['weights'];
  sample: NetworkProjectPlan['sample'];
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

/** The model as a Python project or a notebook, to train or test it outside the app. */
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
  const [assets, setAssets] = useState<ProjectAssets | null>(null);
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
  const edited = changes.length > 0 || ablationLines.length > 0;
  const projectTitle = edited ? `${title}, edited` : title;
  const names = sampleProjectNames(title, edited);
  const reverseSource = demo.input.kind === 'sentences' && demo.input.reverseSource;

  const openProject = () => {
    const saved = weightsToSave(weights, analysis.total);
    setAssets({
      weights: saved.tensors.size
        ? { bytes: safetensorsBytes(saved.tensors), all: saved.all }
        : null,
      sample:
        input?.kind === 'tensor'
          ? { kind: 'tensor', bytes: npyBytes(input.tensor.shape, input.tensor.data) }
          : input?.kind === 'tokens'
            ? { kind: 'sentences', texts: sentencesOf(input, reverseSource) }
            : null,
    });
  };

  const build = useCallback(
    (choices: ProjectChoices) => {
      const model = generated.model;
      if (!model || !assets) throw new Error('The model has no code yet');
      const first = spec.layers[0];
      const last = analysis.layers[analysis.layers.length - 1];
      const shape = last?.output ?? [];
      return networkProject({
        title: projectTitle,
        folder: choices.folder,
        package: choices.package,
        layout: choices.layout,
        readme: choices.readme,
        generated: model,
        inputShape: first?.kind === 'input' ? first.shape.slice() : null,
        vocabularies: spec.layers.flatMap((layer) =>
          layer.kind === 'embedding' ? [layer.vocab] : [],
        ),
        outputs: shape[shape.length - 1] ?? 0,
        output: outputKind(spec),
        training: demo.training,
        labels: demo.labels,
        reverseSource,
        changes,
        ablations: ablationLines,
        countNote: countNote(model),
        weights: choices.include['weights'] === false ? null : assets.weights,
        sample:
          assets.sample?.kind === 'tensor' && choices.include['sample'] === false
            ? null
            : assets.sample,
        notebook: choices.notebook
          ? {
              tokens:
                input?.kind === 'tokens'
                  ? input.sequences.map((sequence) => ({
                      ids: sequence.ids,
                      labels: sequence.labels,
                    }))
                  : null,
            }
          : null,
      });
    },
    [
      input,
      generated.model,
      assets,
      spec,
      analysis,
      projectTitle,
      demo,
      reverseSource,
      changes,
      ablationLines,
    ],
  );

  const includeOptions = useMemo((): IncludeOption[] => {
    if (!assets) return [];
    const options: IncludeOption[] = [];
    if (assets.weights)
      options.push({
        key: 'weights',
        label: assets.weights.all ? 'The weights the pass ran with' : 'The trained weights',
        detail: `${formatBytes(assets.weights.bytes.length)}. ${
          assets.weights.all
            ? 'Every tensor, so predict gives the numbers the app showed.'
            : 'The rest start from PyTorch’s initialization.'
        }`,
      });
    if (assets.sample?.kind === 'tensor')
      options.push({
        key: 'sample',
        label: 'The pass’s input',
        detail: `${formatBytes(assets.sample.bytes.length)}. A NumPy array that predict runs when given no input.`,
      });
    return options;
  }, [assets]);

  const createNotebook = async () => {
    const model = generated.model;
    if (!model || !workspace) return;
    setWriting(true);
    try {
      const separator = workspace.root.includes('\\') ? '\\' : '/';
      const base = projectFolderName(id);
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
        title: projectTitle,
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

  const weightsLine = full
    ? `Every weight the app ran with (${formatBytes(analysis.total * 4)}), ${trainedCount ? 'trained and untrained, ' : ''}so its output matches the pass.`
    : trainedCount
      ? 'The trained weights. The model is too large to save its untrained values, so the rest start from PyTorch’s initialization.'
      : `No weights file: at ${count(analysis.total)} parameters the untrained values would take ${formatBytes(analysis.total * 4)}, so the model starts from PyTorch’s initialization.`;
  const dataLine =
    demo.training.kind === 'mnist'
      ? 'MNIST, which torchvision downloads, prepared the way the paper did.'
      : demo.training.kind === 'image-folder'
        ? 'a folder of images with one subfolder per class, such as ImageNet.'
        : demo.training.kind === 'sentence-pairs'
          ? 'sentence pairs, starting with the pass’s own pair.'
          : 'examples you supply.';

  return (
    <>
      <ExportActions
        ready={Boolean(generated.model)}
        error={generated.error}
        writing={writing}
        onProject={openProject}
        onNotebook={() => void createNotebook()}
        rows={[
          ['Class', generated.model?.className ?? '—'],
          ['PyTorch parameters', generated.model ? count(generated.model.parameters) : '—'],
        ]}
        project={[
          `${generated.model?.className ?? 'The model'} as a PyTorch module, with any layers PyTorch lacks in a module of their own.`,
          `A training script for ${dataLine.replace(/\.$/, '')}; each run logs its metrics for the Runs view.`,
          'A predict script that runs the model on an input and prints its answer.',
          weightsLine,
          'Tests that check the parameter count and the output shape, and a README with the commands.',
          'A notebook that goes through the network a step at a time.',
        ]}
        notebook={[
          'The model code, and a check that PyTorch counts the same parameters.',
          weightsLine,
          input?.kind === 'tensor'
            ? 'The pass’s input as a NumPy file, run through the model.'
            : input?.kind === 'tokens'
              ? 'The pass’s sentence as word IDs, run through the model.'
              : 'The pass’s input, once it has one.',
          `A training loop over ${dataLine}`,
        ]}
        where={workspace ? `notebooks/${projectFolderName(id)} in ${workspace.name}` : null}
      />
      {assets ? (
        <GenerateProject
          title={projectTitle}
          defaultFolder={names.folder}
          defaultPackage={names.package}
          options={includeOptions}
          build={build}
          onClose={() => setAssets(null)}
        />
      ) : null}
    </>
  );
}
