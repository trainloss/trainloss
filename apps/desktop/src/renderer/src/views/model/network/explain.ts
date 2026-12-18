import { inputMaps, type LayerAnalysis, type PassStep } from '@trainloss/models';
import { count } from '../../../lib/format';

/** What a step does to its input, in a sentence or two. */
export function explainStep(step: PassStep, entry: LayerAnalysis): string {
  const { layer } = entry;
  const activation = (name: string | undefined) =>
    ({
      relu: ' Negative sums become 0 (ReLU).',
      sigmoid: ' A sigmoid squashes each sum into 0 to 1.',
      tanh: ' tanh squashes each sum into −1 to 1.',
      'scaled-tanh': ' A scaled tanh squashes each sum into −1.7 to 1.7.',
      gelu: ' GELU keeps positive sums and shrinks negative ones toward 0.',
      threshold: ' A unit fires (1) when its sum is above 0 and stays off (0) otherwise.',
      softmax: ' Softmax turns the scores into probabilities that add up to 1.',
    })[name ?? ''] ?? '';
  switch (layer.kind) {
    case 'input':
      return `What the network reads: ${layer.description || 'the example'}.`;
    case 'conv': {
      const channels = entry.input![0]!;
      const reads = inputMaps(layer, channels).map((maps) => maps.length);
      const low = Math.min(...reads);
      const high = Math.max(...reads);
      const readText =
        low === channels
          ? `all ${channels} input maps`
          : low === high
            ? `${low} of the ${channels} input maps`
            : `${low} to ${high} of the ${channels} input maps`;
      const stride = (layer.stride ?? 1) > 1 ? `, moving ${layer.stride} pixels at a time` : '';
      return `${count(layer.filters)} filters each slide a ${layer.kernel} × ${layer.kernel} window over ${readText}${stride}. At every position a filter multiplies the pixels under it by its weights and adds them up, giving one map per filter.${activation(layer.activation)}`;
    }
    case 'pool': {
      const size = `${layer.size} × ${layer.size}`;
      const text =
        layer.op === 'max'
          ? `Keeps the largest value in each ${size} window, so each map shrinks but its strongest responses stay.`
          : layer.op === 'average'
            ? `Averages each ${size} window, shrinking every map.`
            : `Adds each ${size} window, then multiplies by a trained coefficient and adds a trained bias, one pair per map.`;
      return `${text}${activation(layer.activation)}`;
    }
    case 'global-pool':
      return 'Averages each map down to one number, leaving one value per map.';
    case 'norm':
      if (layer.op === 'batch') {
        return `Rescales each map to mean 0 and spread 1 across its positions, then applies a trained scale and shift.${activation(layer.activation)}`;
      }
      if (layer.op === 'layer') {
        return 'Rescales each position to mean 0 and spread 1 across its values, then applies a trained scale and shift.';
      }
      return 'Divides each value by the strength of the same position in the 5 neighbouring maps, so maps compete: a strong response dims its neighbours.';
    case 'dense': {
      const inputs = entry.input!.reduce((total, size) => total * size, 1);
      if (layer.fixed) {
        return `Each of the ${count(layer.units)} units adds up a random handful of the inputs, some counted as +1 and some as −1, through wiring that is set once and never trained.${activation(layer.activation)}`;
      }
      if (layer.activation === 'rbf') {
        return `Each of the ${layer.units} classes measures how far the ${inputs} inputs are from its stored pattern. The smallest distance wins.`;
      }
      const flatten =
        entry.input!.length === 3 ? ' The maps are laid out as one long list first.' : '';
      return `Each of the ${count(layer.units)} units multiplies all ${count(step.sequence ? entry.input![0]! : inputs)} inputs by its own weights and adds them up.${flatten}${activation(layer.activation)}`;
    }
    case 'embedding': {
      const positions =
        layer.positions?.kind === 'sinusoidal'
          ? ' Sine and cosine waves of different lengths are added so the network can tell positions apart.'
          : layer.positions?.kind === 'learned'
            ? ' A learned vector for each position is added.'
            : '';
      return `Each word ID picks one row of a ${count(layer.vocab)} × ${count(layer.width)} table: a list of ${count(layer.width)} numbers that stands for the word.${positions}`;
    }
    case 'recurrent': {
      const cell =
        layer.cell === 'lstm'
          ? `${count(layer.units)} LSTM cells read the sequence one word at a time. Gates decide what each cell forgets, what it stores and what it passes on.`
          : layer.cell === 'gru'
            ? `${count(layer.units)} GRU cells read the sequence one word at a time, with gates that decide how much of the old state to keep.`
            : `${count(layer.units)} recurrent units read the sequence one word at a time, mixing each word with the state so far.`;
      const start = layer.state
        ? ` It starts from the final state of ${layer.state}, which holds the whole source sentence.`
        : '';
      return `${cell}${start}`;
    }
    case 'residual':
      return 'A bottleneck block: a 1 × 1 convolution narrows the maps, a 3 × 3 convolution looks at neighbourhoods, and a 1 × 1 convolution widens them again. The block’s input is added back through the shortcut, so the block only has to learn a change.';
    case 'transformer': {
      const looks = layer.role === 'decoder' ? 'each earlier position' : 'every position';
      const cross = layer.attends ? ` Then it attends to the ${layer.attends} output.` : '';
      return `Every position looks at ${looks} through ${layer.heads} attention heads and mixes in what it finds.${cross} A feed-forward layer of ${count(layer.ffn)} units then works on each position alone. ${layer.norm === 'post' ? 'Each part is added back and normalized.' : 'Each part reads a normalized copy and is added back.'}`;
    }
  }
}
