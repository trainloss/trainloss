import { specFromConfig, type ArchitectureSpec, type ModelConfig } from './spec';

/** Upper limits that keep a typo from building a model the view cannot draw. */
export const CONFIG_LIMITS: Readonly<Record<string, number>> = {
  num_hidden_layers: 256,
  n_layer: 256,
  num_layers: 256,
  num_attention_heads: 256,
  n_head: 256,
  encoder_attention_heads: 256,
  num_key_value_heads: 256,
  hidden_size: 16_384,
  n_embd: 16_384,
  d_model: 16_384,
};

/** Problems that would stop a transformer configuration from building a model. */
export function checkConfig(config: ModelConfig): {
  spec: ArchitectureSpec | null;
  problems: string[];
} {
  let spec: ArchitectureSpec;
  try {
    spec = specFromConfig(config);
  } catch (error) {
    return { spec: null, problems: [error instanceof Error ? error.message : String(error)] };
  }
  const problems: string[] = [];
  if (spec.hiddenSize % spec.heads !== 0 && !('head_dim' in config)) {
    problems.push(
      `The width (${spec.hiddenSize}) must divide evenly by the number of heads (${spec.heads}).`,
    );
  }
  if (spec.kvHeads && spec.heads % spec.kvHeads !== 0) {
    problems.push(
      `The heads (${spec.heads}) must divide evenly by the key and value heads (${spec.kvHeads}).`,
    );
  }
  for (const [label, value] of [
    ['Layers', spec.layers],
    ['Heads', spec.heads],
    ['Width', spec.hiddenSize],
  ] as const) {
    if (!Number.isFinite(value) || value < 1) problems.push(`${label} must be at least 1.`);
  }
  for (const [key, limit] of Object.entries(CONFIG_LIMITS)) {
    const value = config[key];
    if (typeof value === 'number' && value > limit) {
      problems.push(`${key} is ${value}; TrainLoss draws models up to ${limit}.`);
    }
  }
  return { spec, problems };
}
