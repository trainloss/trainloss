import { create } from 'zustand';
import { errorMessage } from '../lib/bridge';

/** Something the user can do about what a notification says, such as open it. */
export interface NotificationAction {
  label: string;
  run(): void;
}

export interface Notification {
  id: number;
  kind: 'error' | 'info';
  message: string;
  action: NotificationAction | null;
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

export function notify(
  message: string,
  kind: Notification['kind'] = 'info',
  action: NotificationAction | null = null,
): void {
  const id = nextId++;
  useNotifications.setState((state) => ({
    items: [...state.items.slice(-3), { id, kind, message, action }],
  }));
  setTimeout(() => useNotifications.getState().dismiss(id), LIFETIME_MS);
}

export function notifyError(error: unknown): void {
  notify(errorMessage(error), 'error');
}
