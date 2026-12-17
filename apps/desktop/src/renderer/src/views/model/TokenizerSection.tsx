import { visibleText } from '@trainloss/viz';
import { useId, useState } from 'react';
import { invoke } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { count, type DetailRow } from './describe';
import styles from './ModelEditor.module.css';
import { preTokenIndex, utf8Hex, type TokenizerTrace } from './tokenizer';

export interface TokenizerState {
  text: string;
  trace: TokenizerTrace | null;
  error: string | null;
  missingPackage: string | null;
  selected: number | null;
  embeddingNorm: number | null;
}

function Rows({ rows }: { rows: DetailRow[] }) {
  return (
    <dl className={styles.rows}>
      {rows.map(([label, value]) => (
        <div key={label} className={styles.row}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Chips({
  items,
  selected,
  onSelect,
}: {
  items: { key: string; text: string; special?: boolean }[];
  selected?: number | null;
  onSelect?: (index: number) => void;
}) {
  return (
    <ul className={styles.chips}>
      {items.map((item, index) => (
        <li key={item.key}>
          {onSelect ? (
            <button
              type="button"
              className={styles.chip}
              data-special={item.special || undefined}
              aria-pressed={selected === index}
              onClick={() => onSelect(index)}
            >
              {visibleText(item.text)}
            </button>
          ) : (
            <span className={styles.chip}>{visibleText(item.text)}</span>
          )}
        </li>
      ))}
    </ul>
  );
}

export function TokenizerSection({
  state,
  onText,
  onSelect,
  onRetry,
}: {
  state: TokenizerState;
  onText(text: string): void;
  onSelect(index: number | null): void;
  onRetry(): void;
}) {
  const id = useId();
  const [installing, setInstalling] = useState(false);
  const { trace, text, selected } = state;
  const token = trace && selected !== null ? trace.tokens[selected] : undefined;
  const wordIndex = trace && token ? preTokenIndex(trace, token) : null;
  const merges = wordIndex !== null ? trace?.merges?.[wordIndex] : undefined;

  const install = async () => {
    setInstalling(true);
    try {
      await invoke('engine:install', ['tokenizers']);
      onRetry();
    } catch (error) {
      notifyError(error);
    } finally {
      setInstalling(false);
    }
  };

  return (
    <>
      <section className={styles.section}>
        <label htmlFor={id} className={styles.heading}>
          Text
        </label>
        <textarea
          id={id}
          className={styles.textarea}
          spellCheck={false}
          rows={4}
          value={text}
          onChange={(event) => onText(event.target.value)}
        />
        {state.error ? (
          <div className={styles.error}>
            <p className={styles.note}>{state.error}</p>
            {state.missingPackage ? (
              <Button disabled={installing} onClick={() => void install()}>
                {installing ? 'Installing' : `Install ${state.missingPackage}`}
              </Button>
            ) : null}
          </div>
        ) : null}
      </section>

      {trace ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Tokens</h3>
          <Rows
            rows={[
              ['Tokenizer', trace.model],
              ['Vocabulary', count(trace.vocabSize)],
              ['Characters', count(text.length)],
              ['Tokens', count(trace.tokens.length)],
              [
                'Characters per token',
                trace.tokens.length ? (text.length / trace.tokens.length).toFixed(2) : '0',
              ],
            ]}
          />
          <Chips
            items={trace.tokens.map((entry, index) => ({
              key: String(index),
              text: entry.text,
              special: entry.special,
            }))}
            selected={selected}
            onSelect={(index) => onSelect(index === selected ? null : index)}
          />
        </section>
      ) : null}

      {trace && token ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Token {selected}</h3>
          <Rows
            rows={[
              ['ID', String(token.id)],
              ['Piece', token.piece],
              ['Text', visibleText(token.text)],
              ['UTF-8 bytes', utf8Hex(token.text) || 'None'],
              [
                'Characters',
                token.start === null ? 'Not found in the text' : `${token.start} to ${token.end}`,
              ],
              ['Special', token.special ? 'Yes' : 'No'],
              ...(state.embeddingNorm !== null
                ? ([['Embedding norm', state.embeddingNorm.toFixed(4)]] as DetailRow[])
                : []),
            ]}
          />
          {merges && merges.length > 1 ? (
            <>
              <h4 className={styles.subheading}>Merges</h4>
              <ol className={styles.steps}>
                {merges.map((step, index) => (
                  <li key={index}>
                    <Chips
                      items={step.map((part, partIndex) => ({
                        key: `${index}-${partIndex}`,
                        text: part,
                      }))}
                    />
                  </li>
                ))}
              </ol>
            </>
          ) : null}
        </section>
      ) : null}

      {trace?.preTokens ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Pre-tokens</h3>
          {trace.normalized !== null && trace.normalized !== text ? (
            <Rows rows={[['Normalized', visibleText(trace.normalized)]]} />
          ) : null}
          <Chips
            items={trace.preTokens.map((entry, index) => ({
              key: String(index),
              text: entry.text,
            }))}
          />
        </section>
      ) : null}
    </>
  );
}
