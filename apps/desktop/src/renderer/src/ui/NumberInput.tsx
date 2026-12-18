import { useEffect, useRef, type InputHTMLAttributes } from 'react';
import { useDraft } from '../lib/useDraft';

/** How long typing pauses before a number applies. */
const SETTLE_MS = 700;

type Props = Omit<InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange' | 'type'> & {
  value: number | null;
  /** Called with the typed number once typing pauses, on Enter, or when the field is left. */
  onCommit(value: number | null): void;
};

/**
 * A number field that applies what is typed once the typing settles, so a value such as
 * 13 does not first apply as 1. Enter or leaving the field applies it at once, and Escape
 * puts the last applied value back.
 */
export function NumberInput({ value, onCommit, onBlur, onKeyDown, ...rest }: Props) {
  const [text, setText] = useDraft(value === null ? '' : String(value));
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const latest = useRef({ text, value, onCommit });
  useEffect(() => {
    latest.current = { text, value, onCommit };
  });

  const commit = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    const { text: typed, value: applied, onCommit: apply } = latest.current;
    const trimmed = typed.trim();
    const next = trimmed === '' ? null : Number(trimmed);
    if (next !== null && !Number.isFinite(next)) return;
    if (next !== applied) apply(next);
  };

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  return (
    <input
      {...rest}
      type="number"
      value={text}
      onChange={(event) => {
        setText(event.target.value);
        latest.current = { ...latest.current, text: event.target.value };
        if (timer.current) clearTimeout(timer.current);
        timer.current = setTimeout(commit, SETTLE_MS);
      }}
      onBlur={(event) => {
        commit();
        onBlur?.(event);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') commit();
        else if (event.key === 'Escape') {
          if (timer.current) clearTimeout(timer.current);
          timer.current = null;
          setText(value === null ? '' : String(value));
        }
        onKeyDown?.(event);
      }}
    />
  );
}
