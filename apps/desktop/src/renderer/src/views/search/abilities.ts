import { specFromConfig, type ArchitectureSpec } from '@trainloss/models';
import { modelFit, type HubModelDetails } from '@shared/hub';
import { formatBytes } from '../../lib/format';

/** Whether something works: it does, it may, or it does not. */
export type Ability = 'yes' | 'maybe' | 'no';

export interface AbilityRow {
  /** One of the views of an open model. */
  label: string;
  ability: Ability;
  text: string;
}

export function readSpec(config: Record<string, unknown> | null): ArchitectureSpec | null {
  if (!config) return null;
  try {
    return specFromConfig(config);
  } catch {
    return null;
  }
}

/** Which views of a model work once it is open, and why the others do not. */
export function modelAbilities(
  details: HubModelDetails,
  spec: ArchitectureSpec | null,
  memory: number | null,
): AbilityRow[] {
  const { weights, quantized, files, bytes } = details;
  const type = details.type ?? 'this kind of';
  const tokenizer = files.some((file) => file.name === 'tokenizer.json');

  const architecture = (): [Ability, string] => {
    if (spec?.recognized) return ['yes', 'Drawn from its configuration'];
    if (spec) return ['maybe', `Drawn from what ${type} models share with other transformers`];
    if (weights === 'safetensors') return ['yes', 'Drawn from the names and shapes of its tensors'];
    return ['no', 'TrainLoss has no description of it'];
  };
  // Without a description of its layers a model has the first view only.
  if (!spec) {
    const [ability, text] = architecture();
    return [
      { label: 'Architecture', ability, text },
      {
        label: 'Other views',
        ability: 'no',
        text: 'Weights, Tokenizer and Pass need a transformer TrainLoss can describe',
      },
    ];
  }

  const reading = (): [Ability, string] => {
    if (!weights) return ['no', 'None in a format TrainLoss reads'];
    if (weights === 'pytorch') return ['no', 'Needs safetensors, and this model has PyTorch files'];
    if (quantized) return ['no', 'Stored in a compressed form'];
    if (!spec.recognized) return ['maybe', 'Shown where its tensors have the usual names'];
    return ['yes', 'Read a layer at a time'];
  };
  const running = (): [Ability, string] => {
    if (!weights) return ['no', 'Needs weights'];
    if (quantized) return ['no', 'Compressed weights need a library TrainLoss does not install'];
    if (!tokenizer) return ['no', 'Needs a tokenizer.json'];
    if (memory && bytes && bytes > memory) {
      return [
        'no',
        `Its ${formatBytes(bytes)} of weights do not fit in the ${formatBytes(memory)} of memory here`,
      ];
    }
    if (modelFit(details) !== 'runs') return ['maybe', `Not checked with ${type} models`];
    return ['yes', 'Runs your text through every layer'];
  };
  const row = (label: string, [ability, text]: [Ability, string]) => ({ label, ability, text });
  return [
    row('Architecture', architecture()),
    row('Weights', reading()),
    row(
      'Tokenizer',
      tokenizer ? ['yes', 'Shows how text becomes tokens'] : ['no', 'Needs a tokenizer.json'],
    ),
    row('Pass', running()),
  ];
}
