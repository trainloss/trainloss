import styles from './Select.module.css';

interface SelectProps {
  /** What is chosen, such as "License": the menu's accessible name. */
  label: string;
  value: string;
  options: readonly { value: string; label: string }[];
  /** The first entry of a menu that narrows something down, for not narrowing it. */
  any?: string;
  disabled?: boolean;
  onChange(value: string): void;
}

/** A menu as wide as what is chosen in it. One that narrows something down stands out. */
export function Select({ label, value, options, any, disabled, onChange }: SelectProps) {
  // A value from elsewhere, such as the agent, may not be one of the menu's own.
  const known = value === '' || options.some((option) => option.value === value);
  return (
    <select
      aria-label={label}
      className={styles.select}
      data-set={(any !== undefined && value !== '') || undefined}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
    >
      {any === undefined ? null : <option value="">{any}</option>}
      {known ? null : <option value={value}>{value}</option>}
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  );
}
