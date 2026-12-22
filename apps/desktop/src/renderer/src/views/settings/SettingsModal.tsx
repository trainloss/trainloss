import {
  Bot,
  Braces,
  GitBranch,
  Palette,
  Plug,
  SquareTerminal,
  TextCursorInput,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { SETTINGS_SECTIONS, type SettingsSection } from '@shared/settings';
import { closeSettings, useSettingsSection } from './section';
import { SettingsForm } from './SettingsForm';
import styles from './SettingsModal.module.css';
import { tip } from '../../ui/Tooltip';

const ICONS: Record<SettingsSection, LucideIcon> = {
  Appearance: Palette,
  Editor: TextCursorInput,
  Terminal: SquareTerminal,
  Git: GitBranch,
  Python: Braces,
  Agent: Bot,
  Connections: Plug,
};

type Corner = 'nw' | 'ne' | 'sw' | 'se';
const CORNERS: readonly Corner[] = ['nw', 'ne', 'sw', 'se'];
const MIN_WIDTH = 560;
const MIN_HEIGHT = 380;
const SIZE_KEY = 'trainloss.settings.size';
const NAV_KEY = 'trainloss.settings.nav';
const NAV_MIN = 140;
const NAV_MAX = 320;
const NAV_DEFAULT = 196;

interface Size {
  width: number;
  height: number;
}

/** The stylesheet keeps the largest size inside the app, whatever size that has. */
function atLeast(size: Size): Size {
  return { width: Math.max(MIN_WIDTH, size.width), height: Math.max(MIN_HEIGHT, size.height) };
}

function storedSize(): Size | null {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(SIZE_KEY) ?? '') as Partial<Size>;
    if (typeof parsed.width === 'number' && typeof parsed.height === 'number') {
      return atLeast({ width: parsed.width, height: parsed.height });
    }
  } catch {
    // The default size, from the stylesheet.
  }
  return null;
}

function storedNavWidth(): number {
  try {
    const value = Number(window.localStorage.getItem(NAV_KEY));
    if (Number.isFinite(value) && value > 0) return Math.min(NAV_MAX, Math.max(NAV_MIN, value));
  } catch {
    // The default width.
  }
  return NAV_DEFAULT;
}

function store(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // The size is a convenience; it resets next time.
  }
}

const FOCUSABLE =
  'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])';

/**
 * Settings in a window over the app: the sections down the left and the chosen one's
 * settings beside them. It closes with Escape, the close button or a click outside, and
 * its corners and the edge of the sections drag to resize it.
 */
export function SettingsModal() {
  const section = useSettingsSection((state) => state.section);
  const dialog = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState(storedSize);
  const [navWidth, setNavWidth] = useState(storedNavWidth);

  // Focus moves into the window, stays there and goes back where it was on close.
  useEffect(() => {
    const before = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog.current?.focus();
    return () => before?.focus();
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        closeSettings();
        return;
      }
      if (event.key !== 'Tab' || !dialog.current) return;
      const items = [...dialog.current.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (item) => item.offsetParent !== null,
      );
      const first = items[0];
      const last = items[items.length - 1];
      if (!first || !last) return;
      const active = document.activeElement;
      if (event.shiftKey && (active === first || active === dialog.current)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  /** A corner drag grows the window from its middle, so it stays centered. */
  const startResize = (event: ReactPointerEvent<HTMLDivElement>, corner: Corner) => {
    const element = dialog.current;
    if (!element) return;
    event.preventDefault();
    const grip = event.currentTarget;
    grip.setPointerCapture(event.pointerId);
    const start = element.getBoundingClientRect();
    const from = { x: event.clientX, y: event.clientY };
    const onMove = (move: PointerEvent) => {
      const dx = move.clientX - from.x;
      const dy = move.clientY - from.y;
      setSize(
        atLeast({
          width: start.width + (corner.includes('e') ? dx : -dx) * 2,
          height: start.height + (corner.includes('s') ? dy : -dy) * 2,
        }),
      );
    };
    const onUp = () => {
      grip.removeEventListener('pointermove', onMove);
      grip.removeEventListener('pointerup', onUp);
      grip.removeEventListener('pointercancel', onUp);
      const { width, height } = element.getBoundingClientRect();
      store(SIZE_KEY, JSON.stringify({ width, height }));
    };
    grip.addEventListener('pointermove', onMove);
    grip.addEventListener('pointerup', onUp);
    grip.addEventListener('pointercancel', onUp);
  };

  const startNavResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    const element = dialog.current;
    if (!element) return;
    event.preventDefault();
    const grip = event.currentTarget;
    grip.setPointerCapture(event.pointerId);
    const left = element.getBoundingClientRect().left;
    let last = navWidth;
    const onMove = (move: PointerEvent) => {
      last = Math.min(NAV_MAX, Math.max(NAV_MIN, move.clientX - left));
      setNavWidth(last);
    };
    const onUp = () => {
      grip.removeEventListener('pointermove', onMove);
      grip.removeEventListener('pointerup', onUp);
      grip.removeEventListener('pointercancel', onUp);
      store(NAV_KEY, String(Math.round(last)));
    };
    grip.addEventListener('pointermove', onMove);
    grip.addEventListener('pointerup', onUp);
    grip.addEventListener('pointercancel', onUp);
  };

  return createPortal(
    <>
      {/* Closes on a press, so letting go of a resize outside the window leaves it open. */}
      <div className={styles.backdrop} role="presentation" onMouseDown={closeSettings} />
      <div
        ref={dialog}
        className={styles.dialog}
        role="dialog"
        aria-modal="true"
        aria-label="Settings"
        tabIndex={-1}
        style={size ?? undefined}
      >
        {CORNERS.map((corner) => (
          <div
            key={corner}
            className={styles.corner}
            data-corner={corner}
            aria-hidden="true"
            onPointerDown={(event) => startResize(event, corner)}
          />
        ))}
        <nav className={styles.nav} style={{ width: navWidth }} aria-label="Settings sections">
          <div
            className={styles.navEdge}
            role="separator"
            aria-orientation="vertical"
            aria-label="Width of the sections"
            aria-valuenow={Math.round(navWidth)}
            onPointerDown={startNavResize}
          />
          <span className={styles.title}>Settings</span>
          {SETTINGS_SECTIONS.map((name) => {
            const Icon = ICONS[name];
            return (
              <button
                key={name}
                type="button"
                className={styles.navItem}
                aria-current={name === section ? 'page' : undefined}
                onClick={() => useSettingsSection.setState({ section: name })}
              >
                <Icon size={15} strokeWidth={1.8} aria-hidden="true" />
                <span>{name}</span>
              </button>
            );
          })}
        </nav>
        <div className={styles.pane}>
          <header className={styles.head}>
            <h2 className={styles.heading}>{section}</h2>
            <button
              type="button"
              className={styles.close}
              aria-label="Close settings"
              {...tip('Close', { keys: 'Esc' })}
              onClick={closeSettings}
            >
              <X size={16} strokeWidth={1.8} />
            </button>
          </header>
          <div className={styles.scroll}>
            <SettingsForm section={section} />
          </div>
        </div>
      </div>
    </>,
    document.body,
  );
}
