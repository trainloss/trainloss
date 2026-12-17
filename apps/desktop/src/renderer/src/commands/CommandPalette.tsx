import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { fuzzyMatch } from './fuzzy';
import { formatBinding } from './keybindings';
import { usePalette } from './palette';
import { commandLabel, executeCommand, listCommands, type Command } from './registry';
import styles from './CommandPalette.module.css';

interface Item {
  command: Command;
  label: string;
  positions: number[];
}

function Highlighted({ text, positions }: { text: string; positions: number[] }) {
  if (positions.length === 0) return <>{text}</>;
  const marked = new Set(positions);
  return (
    <>
      {[...text].map((char, index) =>
        marked.has(index) ? (
          <mark key={index} className={styles.mark}>
            {char}
          </mark>
        ) : (
          char
        ),
      )}
    </>
  );
}

function PaletteDialog({ onClose }: { onClose(): void }) {
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(0);
  const inputId = useId();
  const listId = useId();
  const listRef = useRef<HTMLUListElement>(null);
  const commands = useMemo(() => listCommands(), []);

  const items = useMemo<Item[]>(() => {
    const matches: (Item & { score: number })[] = [];
    for (const command of commands) {
      const label = commandLabel(command);
      const match = fuzzyMatch(query, label);
      if (match) matches.push({ command, label, positions: match.positions, score: match.score });
    }
    if (query.trim()) matches.sort((a, b) => b.score - a.score);
    return matches;
  }, [commands, query]);

  const run = (item: Item | undefined) => {
    if (!item) return;
    onClose();
    void executeCommand(item.command.id);
  };

  useEffect(() => {
    const option = listRef.current?.querySelector('[aria-selected="true"]');
    option?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      setSelected((index) => Math.min(index + 1, items.length - 1));
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setSelected((index) => Math.max(index - 1, 0));
    } else if (event.key === 'Enter') {
      event.preventDefault();
      run(items[selected]);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      onClose();
    }
  };

  return (
    <div className={styles.backdrop} onMouseDown={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={inputId}
        className={styles.dialog}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <label htmlFor={inputId} className={styles.label}>
          Command
        </label>
        <input
          id={inputId}
          className={styles.input}
          autoFocus
          spellCheck={false}
          autoComplete="off"
          role="combobox"
          aria-expanded="true"
          aria-controls={listId}
          aria-activedescendant={items[selected] ? `${listId}-${selected}` : undefined}
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setSelected(0);
          }}
          onKeyDown={onKeyDown}
        />
        <ul id={listId} role="listbox" ref={listRef} className={styles.list}>
          {items.length === 0 ? <li className={styles.none}>No matching commands</li> : null}
          {items.map((item, index) => (
            <li
              key={item.command.id}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={index === selected}
              className={styles.option}
              onMouseMove={() => setSelected(index)}
              onClick={() => run(item)}
            >
              <span className={styles.optionLabel}>
                <Highlighted text={item.label} positions={item.positions} />
              </span>
              {item.command.keybinding ? (
                <kbd className={styles.kbd}>{formatBinding(item.command.keybinding)}</kbd>
              ) : null}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

export function CommandPalette() {
  const open = usePalette((state) => state.open);
  const hide = usePalette((state) => state.hide);
  return open ? <PaletteDialog onClose={hide} /> : null;
}
