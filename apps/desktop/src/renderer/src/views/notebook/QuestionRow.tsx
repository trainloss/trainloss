import { useEffect, useId, useRef, useState } from 'react';
import styles from './NotebookEditor.module.css';
import type { Question } from './store';

/** When text last went into any field or editor. */
let typedAt = -Infinity;
window.addEventListener('input', () => (typedAt = performance.now()), { capture: true });

/** The line a running cell waits for, under its output. */
export function QuestionRow({
  question,
  onAnswer,
}: {
  question: Question;
  onAnswer(text: string): void;
}) {
  const [text, setText] = useState('');
  const field = useRef<HTMLInputElement>(null);
  const id = useId();

  // Someone who just ran the cell can answer right away. Someone in the middle of typing
  // elsewhere keeps the caret, or the rest of their line would end up as the answer.
  useEffect(() => {
    if (performance.now() - typedAt > 1000) field.current?.focus();
  }, []);

  return (
    <form
      className={styles.question}
      onSubmit={(event) => {
        event.preventDefault();
        // The next question may follow at once, and is answered from the same place.
        typedAt = -Infinity;
        onAnswer(text);
      }}
    >
      {question.prompt ? <label htmlFor={id}>{question.prompt}</label> : null}
      <input
        ref={field}
        id={id}
        type={question.password ? 'password' : 'text'}
        aria-label={question.prompt ? undefined : 'Input'}
        placeholder="Type an answer and press Enter"
        autoComplete="off"
        spellCheck={false}
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
    </form>
  );
}
