import { create } from 'zustand';
import { errorMessage } from '../lib/bridge';

export interface Notification {
  id: number;
  kind: 'error' | 'info';
  message: string;
}

interface NotificationsState {
  items: Notification[];
  dismiss(id: number): void;
}

const LIFETIME_MS = 6000;
let nextId = 1;

export const useNotifications = create<NotificationsState>()((set) => ({
  items: [],
  dismiss: (id) => set((state) => ({ items: state.items.filter((item) => item.id !== id) })),
}));

export function notify(message: string, kind: Notification['kind'] = 'info'): void {
  const id = nextId++;
  useNotifications.setState((state) => ({
    items: [...state.items.slice(-3), { id, kind, message }],
  }));
  setTimeout(() => useNotifications.getState().dismiss(id), LIFETIME_MS);
}

export function notifyError(error: unknown): void {
  notify(errorMessage(error), 'error');
}
