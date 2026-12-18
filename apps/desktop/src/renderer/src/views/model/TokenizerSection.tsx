import { visibleText } from '@trainloss/viz';
import { useId } from 'react';
import { count, type DetailRow } from './describe';
import { Chips, Rows } from './InspectorParts';
import { InstallButton } from './InstallButton';
import styles from './ModelEditor.module.css';
import { preTokenIndex, preTokenTexts, utf8Hex, type TokenizerTrace } from './tokenizer';

export interface TokenizerState {
  text: string;
  trace: TokenizerTrace | null;
  error: string | null;
  missingPackages: string[];
  selected: number | null;
  embeddingNorm: number | null;
}

export function TokenizerSection({
  state,
  onText,
  onSelect,
  onRetry,
  hideText = false,
}: {
  state: TokenizerState;
  onText(text: string): void;
  onSelect(index: number | null): void;
  onRetry(): void;
  /** Shows only the selected token, for a page that has its own text and token list. */
  hideText?: boolean;
}) {
  const id = useId();
  const { trace, text, selected } = state;
  const token = trace && selected !== null ? trace.tokens[selected] : undefined;
  const wordIndex = trace && token ? preTokenIndex(trace, token) : null;
  const merges = wordIndex !== null ? trace?.merges?.[wordIndex] : undefined;

  return (
    <>
      {hideText ? null : (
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
              <InstallButton packages={state.missingPackages} onInstalled={onRetry} />
            </div>
          ) : null}
        </section>
      )}

      {trace && !hideText ? (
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
            items={(preTokenTexts(trace) ?? []).map((entry, index) => ({
              key: String(index),
              text: visibleText(entry),
            }))}
          />
        </section>
      ) : null}
    </>
  );
}
