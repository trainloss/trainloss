import { create } from 'zustand';
import type { Connection, ConnectionsState, ModelChoice, SignIn } from '@shared/connections';
import { errorMessage, invoke, subscribe } from '../lib/bridge';
import { notifyError } from './notifications';

type Models = ModelChoice[] | 'loading' | { error: string };

interface ConnectionsStore {
  state: ConnectionsState | null;
  /** Each connection's models, fetched when first needed. */
  models: Record<string, Models>;
  /** Sign-ins in progress, by connection. */
  signIns: Record<string, SignIn>;
}

export const useConnections = create<ConnectionsStore>()(() => ({
  state: null,
  models: {},
  signIns: {},
}));

let started = false;

/** Follows the connections, which the main process owns. */
export function initConnections(): void {
  if (started) return;
  started = true;
  subscribe('connections:changed', (state) => useConnections.setState({ state }));
  subscribe('connections:signIn', (signIn) =>
    useConnections.setState((store) => {
      const signIns = { ...store.signIns };
      if (signIn.done) delete signIns[signIn.connectionId];
      else signIns[signIn.connectionId] = signIn;
      // A finished sign-in can change which models the account offers.
      const models = signIn.done ? withoutKey(store.models, signIn.connectionId) : store.models;
      return { signIns, models };
    }),
  );
  invoke('connections:state')
    .then((state) => useConnections.setState({ state }))
    .catch(notifyError);
}

let checked = false;

/**
 * Checks who is signed in where, once a session, when the agent or the Connections
 * settings first show. Checking starts Claude Code and Codex, so it waits until needed.
 */
export function checkConnections(force = false): void {
  if (checked && !force) return;
  checked = true;
  invoke('connections:refresh')
    .then((state) => useConnections.setState({ state }))
    .catch(() => undefined);
}

function withoutKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  const next = { ...record };
  delete next[key];
  return next;
}

export function connectionById(id: string | null): Connection | null {
  const state = useConnections.getState().state;
  if (!state) return null;
  const wanted = id ?? state.defaultId;
  return state.connections.find((connection) => connection.id === wanted) ?? null;
}

/** Fetches a connection's models once, unless `fresh`. */
export function loadModels(id: string, fresh = false): void {
  const known = useConnections.getState().models[id];
  if (!fresh && known && (known === 'loading' || Array.isArray(known))) return;
  useConnections.setState((store) => ({ models: { ...store.models, [id]: 'loading' } }));
  invoke('connections:models', id, fresh)
    .then((list) =>
      useConnections.setState((store) => ({ models: { ...store.models, [id]: list } })),
    )
    .catch((error: unknown) =>
      useConnections.setState((store) => ({
        models: { ...store.models, [id]: { error: errorMessage(error) } },
      })),
    );
}

/** Runs a connections request and reports failures. */
export async function connectionAction<T>(work: () => Promise<T>): Promise<T | null> {
  try {
    return await work();
  } catch (error) {
    notifyError(error);
    return null;
  }
}
