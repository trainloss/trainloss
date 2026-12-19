import { create } from 'zustand';
import { rememberMode, type ViewMode } from '../views/model/CanvasOverlay';

/**
 * Requests to show a model in one of its views, from the agent's open_model tool. A model
 * that is not open yet starts in the remembered view; an open one switches when the
 * request arrives.
 */
export const useModeRequest = create<{ source: string | null; mode: ViewMode | null }>()(() => ({
  source: null,
  mode: null,
}));

export function requestMode(source: string, mode: ViewMode): void {
  rememberMode(source, mode);
  useModeRequest.setState({ source, mode });
}

/** Calls `show` each time a view is requested for this model. */
export function onModeRequest(source: string, show: (mode: ViewMode) => void): () => void {
  return useModeRequest.subscribe((request) => {
    if (request.source === source && request.mode) show(request.mode);
  });
}
