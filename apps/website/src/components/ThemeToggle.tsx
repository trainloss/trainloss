'use client';

import { useSyncExternalStore, type ReactNode } from 'react';
import { THEME_STORAGE_KEY } from '@/lib/theme';
import { IconMonitor, IconMoon, IconSun } from './Icons';

type Theme = 'system' | 'light' | 'dark';

const OPTIONS: { value: Theme; label: string; icon: ReactNode }[] = [
  { value: 'system', label: 'Use the system theme', icon: <IconMonitor /> },
  { value: 'light', label: 'Light theme', icon: <IconSun /> },
  { value: 'dark', label: 'Dark theme', icon: <IconMoon /> },
];

/**
 * The theme lives in data-theme on the root element, where the inline script in the layout
 * puts a stored choice before the first paint. The buttons read it from there.
 */
const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function current(): Theme {
  const value = document.documentElement.getAttribute('data-theme');
  return value === 'light' || value === 'dark' ? value : 'system';
}

function choose(theme: Theme) {
  const root = document.documentElement;
  if (theme === 'system') root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', theme);
  try {
    if (theme === 'system') localStorage.removeItem(THEME_STORAGE_KEY);
    else localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Storage can be unavailable, such as with cookies blocked. The choice lasts for this page.
  }
  listeners.forEach((listener) => listener());
}

export function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, current, () => 'system' as Theme);
  return (
    <div className="theme-toggle" role="group" aria-label="Theme">
      {OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-label={option.label}
          aria-pressed={theme === option.value}
          onClick={() => choose(option.value)}
        >
          {option.icon}
        </button>
      ))}
    </div>
  );
}
