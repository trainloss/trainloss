import type { PdfSource } from './papers';

/**
 * What the main process can ask the window to do for the agent's app tools: report what
 * is open, open models and papers, change a model's architecture the way its settings
 * panel does, and read a PDF's text with the window's PDF reader.
 */

export type ModelViewMode = 'architecture' | 'weights' | 'tokenizer' | 'pass';

export const MODEL_VIEW_MODES: readonly ModelViewMode[] = [
  'architecture',
  'weights',
  'tokenizer',
  'pass',
];

export type AppCommand =
  | { name: 'view' }
  | { name: 'open-model'; source: string; mode: ModelViewMode | null }
  /**
   * For a transformer, `changes` maps config keys to new values, and null puts a key back
   * to the model's own value. For a network, `changes` is `{ "layers": [...] }`.
   */
  | { name: 'edit-architecture'; source: string; changes: Record<string, unknown> }
  | { name: 'reset-architecture'; source: string }
  | { name: 'pdf-text'; pdf: PdfSource; first: number; maxCharacters: number }
  | { name: 'open-pdf'; pdf: PdfSource; title: string };

export interface AppRequest {
  id: string;
  command: AppCommand;
}

/** The window's answer: text for the agent, or why the command failed. */
export interface AppReply {
  id: string;
  ok: boolean;
  text: string;
}
