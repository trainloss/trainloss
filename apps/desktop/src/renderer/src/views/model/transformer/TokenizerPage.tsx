import { visibleText } from '@trainloss/viz';
import { useEffect } from 'react';
import { count } from '../describe';
import { InstallButton } from '../InstallButton';
import styles from '../network/Network.module.css';
import { ScaleKey, VectorView } from '../network/viz';
import { absMax } from '../network/colors';
import { preTokenTexts } from '../tokenizer';
import { TokenizerSection } from '../TokenizerSection';
import type { useTokenizer } from '../useTokenizer';
import inspector from '../ModelEditor.module.css';
import own from './Transformer.module.css';

const SAMPLE =
  'Tokenizers split text into pieces: unbelievably, “tokenization” isn’t always intuitive! 12345 🙂';

/** How text becomes token IDs: the text marked by token, each stage of the tokenizer, and one token's vector. */
export function TokenizerPage({ tokenizer }: { tokenizer: ReturnType<typeof useTokenizer> }) {
  const { state, vector } = tokenizer;
  const { trace, text, selected } = state;

  // Start with a sentence that shows splits, merges and special characters.
  useEffect(() => {
    if (!text) tokenizer.setText(SAMPLE);
    // Only on first open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The text with each token's characters marked, alternating colors so the boundaries show.
  const pieces: { text: string; token: number | null }[] = [];
  if (trace) {
    let at = 0;
    trace.tokens.forEach((token, index) => {
      if (token.start === null || token.end === null || token.start < at) return;
      if (token.start > at) pieces.push({ text: text.slice(at, token.start), token: null });
      pieces.push({ text: text.slice(token.start, token.end), token: index });
      at = token.end;
    });
    if (at < text.length) pieces.push({ text: text.slice(at), token: null });
  }

  return (
    <div className={own.tokenizer}>
      <section className={own.tokenizerMain}>
        <header className={styles.pageHeader}>
          <div>
            <h2>Tokenizer</h2>
            <p className={styles.muted}>
              The model never sees letters. The tokenizer normalizes the text, splits it into words
              and spaces, breaks those into pieces from its vocabulary, and gives each piece an ID.
              Type anything; click a token to see it.
            </p>
          </div>
        </header>
        <textarea
          className={own.text}
          rows={4}
          spellCheck={false}
          aria-label="Text to tokenize"
          value={text}
          onChange={(event) => tokenizer.setText(event.target.value)}
        />
        {state.error ? (
          <div className={own.problem}>
            <p className={styles.muted}>{state.error}</p>
            <InstallButton packages={state.missingPackages} onInstalled={tokenizer.retry} />
          </div>
        ) : null}
        {trace ? (
          <div className={own.pipeline}>
            <dl className={styles.stats}>
              <div>
                <dt>Tokenizer</dt>
                <dd>{trace.model}</dd>
              </div>
              <div>
                <dt>Vocabulary</dt>
                <dd>{count(trace.vocabSize)}</dd>
              </div>
              <div>
                <dt>Characters</dt>
                <dd>{count(text.length)}</dd>
              </div>
              <div>
                <dt>Tokens</dt>
                <dd>{count(trace.tokens.length)}</dd>
              </div>
              <div>
                <dt>Characters per token</dt>
                <dd>
                  {trace.tokens.length ? (text.length / trace.tokens.length).toFixed(2) : '0'}
                </dd>
              </div>
            </dl>
            <section className={own.stage}>
              <h4>1. The text, marked by token</h4>
              <p className={own.marked}>
                {pieces.map((piece, index) =>
                  piece.token === null ? (
                    <span key={index}>{piece.text}</span>
                  ) : (
                    <span
                      key={index}
                      role="button"
                      tabIndex={0}
                      className={own.piece}
                      data-tone={piece.token % 4}
                      aria-pressed={piece.token === selected}
                      onClick={() =>
                        tokenizer.select(piece.token === selected ? null : piece.token)
                      }
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') tokenizer.select(piece.token);
                      }}
                    >
                      {piece.text}
                    </span>
                  ),
                )}
              </p>
            </section>
            {trace.preTokens ? (
              <section className={own.stage}>
                <h4>2. Split into words and spaces (pre-tokens)</h4>
                <div className={own.tokenRow}>
                  {(preTokenTexts(trace) ?? []).map((entry, index) => (
                    <span key={index} className={own.token}>
                      {visibleText(entry)}
                    </span>
                  ))}
                </div>
              </section>
            ) : null}
            <section className={own.stage}>
              <h4>{trace.preTokens ? '3.' : '2.'} Pieces from the vocabulary</h4>
              <div className={own.tokenRow}>
                {trace.tokens.map((token, index) => (
                  <button
                    key={index}
                    type="button"
                    className={own.token}
                    aria-pressed={index === selected}
                    data-special={token.special || undefined}
                    onClick={() => tokenizer.select(index === selected ? null : index)}
                  >
                    <span>{visibleText(token.text)}</span>
                    <span className={own.tokenId}>{token.id}</span>
                  </button>
                ))}
              </div>
            </section>
            <section className={own.stage}>
              <h4>{trace.preTokens ? '4.' : '3.'} What the model reads</h4>
              <ol className={own.ids}>
                {trace.tokens.map((token, index) => (
                  <li key={index} data-selected={index === selected || undefined}>
                    {token.id}
                  </li>
                ))}
              </ol>
            </section>
          </div>
        ) : null}
      </section>
      <aside className={own.tokenizerSide} aria-label="Selected token">
        {trace && selected !== null ? (
          <>
            <TokenizerSection
              state={{ ...state, trace: { ...trace, preTokens: null } }}
              onText={tokenizer.setText}
              onSelect={tokenizer.select}
              onRetry={tokenizer.retry}
              hideText
            />
            {vector ? (
              <section className={inspector.section}>
                <h3 className={inspector.heading}>Its embedding</h3>
                <p className={inspector.note}>
                  The row of the embedding table this ID picks: {count(vector.length)} numbers the
                  first layer reads.
                </p>
                <VectorView values={vector} maxWidth={286} />
                <ScaleKey scale={absMax(vector)} />
              </section>
            ) : null}
          </>
        ) : (
          <section className={inspector.section}>
            <p className={inspector.note}>
              Click a token to see its ID, bytes, merges and embedding.
            </p>
          </section>
        )}
      </aside>
    </div>
  );
}
