import { X } from 'lucide-react';
import { useEffect, useId, useRef, type FormEvent, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import styles from './Dialog.module.css';
import { IconButton } from './IconButton';

const FOCUSABLE =
  'button:not(:disabled), input:not(:disabled), select:not(:disabled), [tabindex="0"]';

/**
 * A small window over the workbench for one decision, with its buttons at the bottom. Tab
 * stays inside it, and Escape or a press beside it closes it.
 */
export function Dialog({
  title,
  subtitle,
  footer,
  onSubmit,
  onClose,
  children,
}: {
  title: string;
  subtitle?: ReactNode;
  footer: ReactNode;
  onSubmit(): void;
  onClose(): void;
  children: ReactNode;
}) {
  const titleId = useId();
  const form = useRef<HTMLFormElement>(null);

  // The focus goes back to where it was when the dialog opened.
  useEffect(() => {
    const before = document.activeElement;
    const [first] =
      form.current?.querySelectorAll<HTMLElement>(`[data-body] :is(${FOCUSABLE})`) ?? [];
    (first ?? form.current)?.focus();
    return () => {
      if (before instanceof HTMLElement && before.isConnected) before.focus();
    };
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        onClose();
      }
      if (event.key !== 'Tab' || !form.current) return;
      const stops = [...form.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
      const edge = event.shiftKey ? stops[0] : stops.at(-1);
      const inside = form.current.contains(document.activeElement);
      if (inside && document.activeElement !== edge) return;
      event.preventDefault();
      (event.shiftKey ? stops.at(-1) : stops[0])?.focus();
    };
    window.addEventListener('keydown', onKey, { capture: true });
    return () => window.removeEventListener('keydown', onKey, { capture: true });
  }, [onClose]);

  return createPortal(
    <div className={styles.backdrop} onMouseDown={onClose}>
      <form
        ref={form}
        className={styles.dialog}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        onMouseDown={(event) => event.stopPropagation()}
        onSubmit={(event: FormEvent) => {
          event.preventDefault();
          onSubmit();
        }}
      >
        <header className={styles.header}>
          <div>
            <h2 id={titleId}>{title}</h2>
            {subtitle ? <p>{subtitle}</p> : null}
          </div>
          <IconButton label="Close" keys="Esc" onClick={onClose}>
            <X size={15} strokeWidth={1.8} />
          </IconButton>
        </header>
        <div className={styles.body} data-body>
          {children}
        </div>
        <footer className={styles.footer}>{footer}</footer>
      </form>
    </div>,
    document.body,
  );
}
