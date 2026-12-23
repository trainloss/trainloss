import { Search, X } from 'lucide-react';
import { IconButton } from './IconButton';
import styles from './SideSearch.module.css';

/** The search field over a side view's lists. */
export function SideSearch({
  label,
  value,
  onChange,
  onSubmit,
}: {
  label: string;
  value: string;
  onChange(value: string): void;
  /** Enter, once something is typed. */
  onSubmit(): void;
}) {
  return (
    <div className={styles.field}>
      <Search size={13} strokeWidth={1.8} aria-hidden />
      <input
        type="text"
        aria-label={label}
        placeholder={label}
        spellCheck={false}
        autoComplete="off"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return;
          if (event.key === 'Enter' && value.trim()) onSubmit();
          if (event.key === 'Escape' && value) onChange('');
        }}
      />
      {value ? (
        <IconButton label="Clear" size="sm" onClick={() => onChange('')}>
          <X size={12} strokeWidth={2} />
        </IconButton>
      ) : null}
    </div>
  );
}
