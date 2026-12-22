import { useEffect, useRef, type InputHTMLAttributes } from 'react';
import { useDraft } from '../lib/useDraft';

/** How long typing pauses before a number applies. */
const SETTLE_MS = 700;

type Props = Omit<
  InputHTMLAttributes<HTMLInputElement>,
  'value' | 'onChange' | 'type' | 'min' | 'max'
> & {
  value: number | null;
  min: number;
  max?: number | undefined;
  /** Called with a whole number within the limits. */
  onCommit(value: number): void;
  /** Called when the field is left empty. Without it, the last number comes back. */
  onClear?: () => void;
};

/**
 * A field for whole numbers. A number applies once the typing settles, so a value such as
 * 13 does not first apply as 1. Enter or leaving the field applies it at once, moved to the
 * nearest limit when it is outside them, and Escape puts the last number back.
 */
export function NumberInput({
  value,
  min,
  max = Infinity,
  onCommit,
  onClear,
  onBlur,
  onKeyDown,
  ...rest
}: Props) {
  const shown = value === null ? '' : String(value);
  const [text, setText] = useDraft(shown);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const stop = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
  };
  const apply = (done: boolean) => {
    stop();
    const typed = text.trim();
    const number = typed ? Math.round(Number(typed)) : NaN;
    const within = Math.min(max, Math.max(min, number));
    // Half of a number may be outside the limits, so those wait until the field is left.
    if (!done && within !== number) return;
    if (Number.isNaN(number)) {
      if (!typed && onClear && value !== null) onClear();
      setText(shown);
      return;
    }
    setText(String(within));
    if (within !== value) onCommit(within);
  };
  const latest = useRef(apply);
  useEffect(() => {
    latest.current = apply;
  });
  useEffect(() => stop, []);

  return (
    <input
      {...rest}
      type="number"
      min={min}
      max={Number.isFinite(max) ? max : undefined}
      value={text}
      onChange={(event) => {
        setText(event.target.value);
        stop();
        timer.current = setTimeout(() => latest.current(false), SETTLE_MS);
      }}
      onBlur={(event) => {
        apply(true);
        onBlur?.(event);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') apply(true);
        else if (event.key === 'Escape') {
          stop();
          setText(shown);
        }
        onKeyDown?.(event);
      }}
    />
  );
}
