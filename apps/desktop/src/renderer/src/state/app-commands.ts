import {
  analyzeNetwork,
  checkConfig,
  checkNetwork,
  countParameters,
  LANDMARK_MODELS,
  networkLandmarkFor,
  specFromConfig,
  type ModelConfig,
  type NetworkSpec,
} from '@trainloss/models';
import type { AppCommand, AppRequest, ModelViewMode } from '@shared/app-commands';
import { hubSource } from '@shared/models';
import { paperKey, type PdfSource } from '@shared/papers';
import { saveTabs, unsavedTabs } from '../editor/actions';
import { errorMessage, invoke, subscribe } from '../lib/bridge';
import { relativeTo } from '../lib/paths';
import { rememberedMode } from '../views/model/CanvasOverlay';
import {
  describeConfigChanges,
  describeTransformerAblations,
} from '../views/model/transformer/TransformerEdit';
import { pdfText } from '../views/pdf/read';
import { openSearch, useSearch } from '../views/search/store';
import { customModelFor } from './custom-models';
import { editorTitle, useEditors, type EditorTab } from './editors';
import { requestMode } from './model-mode';
import { NO_TRANSFORMER_ABLATIONS, useModelEdits } from './model-edits';
import { useWorkspace } from './workspace';

/**
 * Carries out what the main process asks for the agent's app tools, and answers with text
 * for the agent. Changes go through the same stores the model panel writes, so the views
 * rebuild exactly as when the user makes them.
 */

function modelName(source: string): string {
  return editorTitle({ kind: 'model', source });
}

/** The published layers of a network model, or null for a transformer. */
function publishedNetwork(source: string): NetworkSpec | null {
  const landmark = networkLandmarkFor(source);
  if (landmark) return landmark.network;
  const custom = customModelFor(source);
  return custom?.architecture.kind === 'network' ? custom.architecture.network : null;
}

/** The transformer configuration the model's edits apply to. */
async function baseConfig(source: string): Promise<ModelConfig> {
  const custom = customModelFor(source);
  if (custom?.architecture.kind === 'transformer') return custom.architecture.config;
  const landmark = LANDMARK_MODELS.find((model) => hubSource(model.id) === source);
  if (landmark) return landmark.config;
  const info = await invoke('models:inspect', source);
  if (!info.config) throw new Error(`${modelName(source)} has no config.json to change`);
  return info.config;
}

function shown(path: string): string {
  const root = useWorkspace.getState().workspace?.root;
  return root ? relativeTo(root, path) : path;
}

/** What the Search page shows. */
function describeSearch(): string {
  const { kind, text, detail } = useSearch.getState();
  const looking = `Search page: ${kind}${text.trim() ? ` for “${text.trim()}”` : ''}`;
  return detail ? `${looking}, with ${detail.id} shown` : looking;
}

function tabLine(tab: EditorTab, active: boolean): string {
  const mark = active ? ' (active)' : '';
  switch (tab.input.kind) {
    case 'model':
      return `- ${tab.title}: model, source ${tab.input.source}${mark}`;
    case 'paper':
      return `- ${tab.title}: paper ${tab.input.key}${mark}`;
    case 'file':
      return `- ${tab.title}: file ${shown(tab.input.path)}${mark}`;
    case 'search':
      return `- ${describeSearch()}${mark}`;
    default:
      return `- ${tab.title}: ${tab.input.kind}${mark}`;
  }
}

/** A model's view and the user's changes to it. */
function modelState(source: string): string[] {
  const network = publishedNetwork(source);
  const edits = useModelEdits.getState().bySource[source];
  const lines = [`${modelName(source)}, source ${source}, in the ${rememberedMode(source)} view.`];
  if (network) {
    if (edits?.spec) {
      lines.push(
        `Its layers are changed: ${edits.spec.layers.length} layers and ${analyzeNetwork(edits.spec).total.toLocaleString('en-US')} parameters, against ${network.layers.length} and ${analyzeNetwork(network).total.toLocaleString('en-US')} as published.`,
      );
    } else lines.push('Its layers are as published.');
    const skipped = edits?.ablations?.skipped.length ?? 0;
    if (skipped) lines.push(`${skipped} layers are skipped.`);
    const silenced = Object.keys(edits?.ablations?.silenced ?? {}).length;
    if (silenced) lines.push(`Units or maps are switched off in ${silenced} layers.`);
    return lines;
  }
  const overrides = (edits?.config ?? {}) as Record<string, unknown>;
  const keys = Object.keys(overrides);
  lines.push(
    keys.length
      ? `Its architecture is changed: ${keys.map((key) => `${key} = ${JSON.stringify(overrides[key])}`).join(', ')}.`
      : 'Its architecture is as published.',
  );
  const off = describeTransformerAblations(edits?.transformerAblations ?? NO_TRANSFORMER_ABLATIONS);
  if (off.length) lines.push(...off);
  return lines;
}

function describeView(): string {
  const { tabs, activeId } = useEditors.getState();
  if (!tabs.length) return 'Nothing is open in the editor area.';
  const active = tabs.find((tab) => tab.id === activeId);
  const lines = ['Open tabs:', ...tabs.map((tab) => tabLine(tab, tab.id === activeId))];
  const models = tabs.filter((tab) => tab.input.kind === 'model');
  for (const tab of models) {
    if (tab.input.kind !== 'model') continue;
    lines.push('', ...modelState(tab.input.source));
  }
  if (active?.input.kind !== 'model')
    lines.push('', `The active tab is ${active?.title ?? 'none'}.`);
  return lines.join('\n');
}

function openModel(source: string, mode: ModelViewMode | null): string {
  if (mode === 'tokenizer' && publishedNetwork(source)) {
    throw new Error('Layered networks have no tokenizer view');
  }
  const custom = customModelFor(source);
  if (
    mode &&
    mode !== 'architecture' &&
    custom?.architecture.kind === 'transformer' &&
    !custom.repository
  ) {
    throw new Error(
      `${custom.name} has no released checkpoint in its entry, so only its architecture view works. Give the entry a repository to read weights, tokens and the pass.`,
    );
  }
  if (mode) requestMode(source, mode);
  useEditors.getState().open({ kind: 'model', source });
  return `Opened ${modelName(source)}${mode ? ` in the ${mode} view` : ''}.`;
}

function editNetwork(source: string, published: NetworkSpec, changes: Record<string, unknown>) {
  const keys = Object.keys(changes);
  if (keys.length !== 1 || keys[0] !== 'layers') {
    throw new Error('For a layered network, changes must be {"layers": [...]}, the whole new list');
  }
  const { network, problems } = checkNetwork({ layers: changes['layers'] });
  if (!network) throw new Error(`Nothing changed:\n- ${problems.join('\n- ')}`);
  useModelEdits.getState().update(source, { spec: network });
  useEditors.getState().open({ kind: 'model', source });
  const before = analyzeNetwork(published).total;
  const after = analyzeNetwork(network).total;
  return `Changed the layers of ${modelName(source)}: ${network.layers.length} layers (published: ${published.layers.length}), ${after.toLocaleString('en-US')} parameters (published: ${before.toLocaleString('en-US')}). The view, the pass and the exported code use them.`;
}

async function editTransformer(source: string, changes: Record<string, unknown>) {
  const base = await baseConfig(source);
  const current = (useModelEdits.getState().bySource[source]?.config ?? {}) as Record<
    string,
    unknown
  >;
  const next = { ...current };
  for (const [key, value] of Object.entries(changes)) {
    if (value === null || JSON.stringify(value) === JSON.stringify(base[key])) delete next[key];
    else next[key] = value;
  }
  const { spec, problems } = checkConfig({ ...base, ...next });
  if (!spec || problems.length) throw new Error(`Nothing changed:\n- ${problems.join('\n- ')}`);
  // A key the configuration reader does not use would change nothing.
  const after = JSON.stringify(spec);
  const unused = Object.keys(changes).filter((key) => {
    if (changes[key] === null || !(key in next)) return false;
    const without = { ...base, ...next };
    if (key in base) without[key] = base[key];
    else delete without[key];
    return JSON.stringify(specFromConfig(without)) === after;
  });
  if (unused.length) {
    throw new Error(
      `Nothing changed: ${unused.join(', ')} ${unused.length > 1 ? 'are not keys' : 'is not a key'} this model's configuration reader uses. describe_model shows its config.json.`,
    );
  }
  useModelEdits.getState().update(source, { config: next });
  useEditors.getState().open({ kind: 'model', source });
  const lines = describeConfigChanges(base, next);
  const before = countParameters(specFromConfig(base)).total;
  const total = countParameters(spec).total;
  return [
    `Changed ${modelName(source)}. Its changes from the published model now:`,
    ...(lines.length
      ? lines.map((line) => `- ${line}`)
      : ['- None; it is back to the published model.']),
    `Parameters: ${total.toLocaleString('en-US')} (published: ${before.toLocaleString('en-US')}).`,
    'The view, the pass and the exported code use the change; weights from the checkpoint no longer fit a changed shape.',
  ].join('\n');
}

async function editArchitecture(source: string, changes: Record<string, unknown>): Promise<string> {
  if (!changes || typeof changes !== 'object' || Array.isArray(changes)) {
    throw new Error('changes must be an object');
  }
  const network = publishedNetwork(source);
  return network ? editNetwork(source, network, changes) : editTransformer(source, changes);
}

function openPdf(pdf: PdfSource, title: string): string {
  if (pdf.kind === 'file') useEditors.getState().open({ kind: 'file', path: pdf.path });
  else useEditors.getState().open({ kind: 'paper', key: paperKey(pdf.ref), title });
  return `Opened ${title} in the PDF viewer.`;
}

async function run(command: AppCommand): Promise<string> {
  switch (command.name) {
    case 'view':
      return describeView();
    case 'open-model':
      return openModel(command.source, command.mode);
    case 'edit-architecture':
      return editArchitecture(command.source, command.changes);
    case 'reset-architecture':
      useModelEdits.getState().reset(command.source);
      useEditors.getState().open({ kind: 'model', source: command.source });
      return `${modelName(command.source)} is back to its published architecture, with every layer and head on.`;
    case 'pdf-text':
      return pdfText(command.pdf, command.first, command.maxCharacters);
    case 'open-pdf':
      return openPdf(command.pdf, command.title);
    case 'open-search': {
      const { kind, id, text } = command;
      openSearch({ kind, quiet: true, ...(id ? { id } : { text }) });
      return id
        ? `The Search page shows ${id}.`
        : `The Search page shows ${kind}${text ? ` for “${text}”` : ''}.`;
    }
    case 'save-files':
      if (!(await saveTabs(unsavedTabs(useEditors.getState().tabs)))) {
        throw new Error('Some files are still unsaved');
      }
      return 'Saved every file.';
  }
}

let listening = false;

/** Answers the main process's commands for as long as the window is open. */
export function answerAppCommands(): void {
  if (listening) return;
  listening = true;
  subscribe('app:command', ({ id, command }: AppRequest) => {
    run(command).then(
      (text) => invoke('app:reply', { id, ok: true, text }),
      (error: unknown) => invoke('app:reply', { id, ok: false, text: errorMessage(error) }),
    );
  });
}
