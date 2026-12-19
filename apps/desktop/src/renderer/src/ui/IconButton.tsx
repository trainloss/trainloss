import type { ButtonHTMLAttributes, ReactNode } from 'react';
import styles from './IconButton.module.css';
import { tip, type TooltipSide } from './Tooltip';

interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  /** What the button does, a few words: its accessible name and its tooltip. */
  label: string;
  /** The keyboard shortcut, shown in the tooltip after the label. */
  keys?: string | null;
  /** Where the tooltip opens; below the button unless said. */
  tooltipSide?: TooltipSide;
  active?: boolean;
  size?: 'sm' | 'md' | 'lg';
  children: ReactNode;
}

export function IconButton({
  label,
  keys = null,
  tooltipSide,
  active = false,
  size = 'md',
  className,
  children,
  ...rest
}: IconButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      {...tip(label, { keys, side: tooltipSide })}
      data-active={active || undefined}
      data-size={size}
      className={className ? `${styles.button} ${className}` : styles.button}
      {...rest}
    >
      {children}
    </button>
  );
}
