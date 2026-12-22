import type { TextEncoding } from '@shared/ipc';
import { create } from 'zustand';

/** What each encoding is called in the status bar. Plain UTF-8 goes without saying. */
export const ENCODING_NAMES: Record<TextEncoding, string> = {
  'utf-8': 'UTF-8',
  'utf-8-bom': 'UTF-8 with BOM',
  'utf-16le': 'UTF-16 LE',
  'utf-16be': 'UTF-16 BE',
  'windows-1252': 'Windows-1252',
};

/** Details about the active editor shown in the status bar. */
interface StatusState {
  cursor: { line: number; column: number; selected: number } | null;
  language: string | null;
  encoding: TextEncoding | null;
}

export const useStatus = create<StatusState>()(() => ({
  cursor: null,
  language: null,
  encoding: null,
}));
