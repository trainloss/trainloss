import { ArrowLeft, ChevronRight, Info, ZoomIn } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { tip } from '../../../ui/Tooltip';
import type { Calc, Line, Piece } from './plain';
import styles from './PlainCalc.module.css';

/** Above this many numbers that open, a step writes them as plain text that still opens. */
const BUTTON_LIMIT = 1500;

function Pieces<Z>({
  pieces,
  onOpen,
  light,
}: {
  pieces: Piece<Z>[];
  onOpen(target: Z): void;
  /** Writes openers without a button each, for steps with very many of them. */
  light: boolean;
}) {
  return (
    <>
      {pieces.map((piece, index) => {
        if (typeof piece === 'string') return piece;
        return light ? (
          <span
            key={index}
            className={styles.open}
            onClick={(event) => {
              event.stopPropagation();
              onOpen(piece.open);
            }}
          >
            {piece.text}
          </span>
        ) : (
          <button
            key={index}
            type="button"
            className={styles.open}
            onClick={(event) => {
              event.stopPropagation();
              onOpen(piece.open);
            }}
          >
            {piece.text}
          </button>
        );
      })}
    </>
  );
}

function Lines<Z>({ lines, onOpen }: { lines: Line<Z>[]; onOpen(target: Z): void }) {
  let openers = 0;
  for (const line of lines)
    for (const piece of line.pieces) if (typeof piece !== 'string') openers += 1;
  const light = openers > BUTTON_LIMIT;
  return (
    <div className={styles.lines}>
      {lines.map((line, index) => (
        <div key={index} className={styles.line}>
          <span className={styles.lead}>{line.lead}</span>
          <span className={styles.text}>
            <Pieces pieces={line.pieces} onOpen={onOpen} light={light} />
          </span>
        </div>
      ))}
    </div>
  );
}

/**
 * A calculation as plain math: the input, each step with its numbers put in, and the
 * output. The current step is written out; the others show their titles. Clicking a step
 * goes to it and says why it is done and the rule it applies.
 */
export function PlainCalcView<Z>({
  calc,
  current,
  onStep,
  onOpen,
  captions = null,
}: {
  calc: Calc<Z>;
  /** The step being looked at, or -1 for none. */
  current: number;
  onStep(index: number): void;
  onOpen(target: Z): void;
  /** A short note after each step's title, such as how many heads are switched off. */
  captions?: (string | null)[] | null;
}) {
  const [explained, setExplained] = useState<number | null>(null);
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    const item = list.current?.querySelector<HTMLElement>('[data-current]');
    item?.scrollIntoView({ block: 'nearest' });
  }, [current, calc]);

  return (
    <div className={styles.calc}>
      {calc.warning ? <p className={styles.warning}>{calc.warning}</p> : null}
      {calc.input.length ? (
        <div className={styles.block}>
          <p className={styles.label}>Input</p>
          <Lines lines={calc.input} onOpen={onOpen} />
        </div>
      ) : null}
      <ol ref={list} className={styles.steps}>
        {calc.steps.map((step, index) => {
          const isCurrent = index === current;
          const why = isCurrent && explained === index;
          return (
            <li key={index} className={styles.step} data-current={isCurrent || undefined}>
              <div className={styles.head}>
                <button
                  type="button"
                  className={styles.stepButton}
                  aria-expanded={why}
                  onClick={() => {
                    if (isCurrent) setExplained(why ? null : index);
                    else {
                      setExplained(index);
                      onStep(index);
                    }
                  }}
                >
                  <span className={styles.stepNo}>Step {index + 1}</span>
                  <span className={styles.stepTitle}>{step.title}</span>
                  {captions?.[index] ? (
                    <span className={styles.caption}>{captions[index]}</span>
                  ) : null}
                </button>
                {step.open ? (
                  <button
                    type="button"
                    className={styles.zoom}
                    aria-label={`Zoom into ${step.open.label}`}
                    onClick={() => onOpen(step.open!.target)}
                  >
                    <ZoomIn size={12} strokeWidth={1.8} />
                    Zoom in
                  </button>
                ) : null}
              </div>
              {isCurrent ? <Lines lines={step.lines} onOpen={onOpen} /> : null}
              {why ? (
                <div className={styles.why}>
                  <p>{step.why}</p>
                  <p className={styles.formula}>{step.formula}</p>
                </div>
              ) : null}
            </li>
          );
        })}
      </ol>
      {calc.output.length ? (
        <div className={styles.block}>
          <p className={styles.label}>Output</p>
          <Lines lines={calc.output} onOpen={onOpen} />
        </div>
      ) : null}
    </div>
  );
}

/** Where a zoomed-in view is, from the whole model down: each name goes back up to it. */
export function ZoomTrail({
  names,
  onGo,
}: {
  names: string[];
  /** Goes to the part at that depth, 0 being the whole model. */
  onGo(depth: number): void;
}) {
  if (names.length < 2) return null;
  return (
    <nav className={styles.trail} aria-label="Zoom">
      <button
        type="button"
        className={styles.back}
        aria-label={`Back to ${names[names.length - 2]}`}
        {...tip(`Back to ${names[names.length - 2]}`)}
        onClick={() => onGo(names.length - 2)}
      >
        <ArrowLeft size={13} strokeWidth={1.8} />
      </button>
      {names.map((name, depth) => (
        <span key={depth} className={styles.crumb}>
          {depth > 0 ? <ChevronRight size={11} strokeWidth={1.8} aria-hidden="true" /> : null}
          {depth === names.length - 1 ? (
            <span aria-current="location">{name}</span>
          ) : (
            <button type="button" onClick={() => onGo(depth)}>
              {name}
            </button>
          )}
        </span>
      ))}
    </nav>
  );
}

/** The calculation of a pass, written along the bottom of the 3D view. */
export function CalcCard({
  title,
  info = null,
  trail = null,
  subtitle,
  note = null,
  children,
  busy = false,
  error = null,
}: {
  title: string;
  /** More about where the numbers come from, in a tooltip on an icon after the title. */
  info?: string | null;
  /** The way back up from a part zoomed into. */
  trail?: ReactNode;
  subtitle?: ReactNode;
  /** A line under the calculation, such as where the numbers came from. */
  note?: ReactNode;
  children: ReactNode;
  busy?: boolean;
  error?: string | null;
}) {
  return (
    <section className={styles.card} aria-label={`Calculation: ${title}`}>
      <header className={styles.header}>
        {trail}
        <h3 className={styles.title}>
          {title}
          {info ? (
            <button
              type="button"
              className={styles.info}
              aria-label="About these numbers"
              {...tip(info)}
            >
              <Info size={13} strokeWidth={1.8} />
            </button>
          ) : null}
        </h3>
        {subtitle ? <div className={styles.subtitle}>{subtitle}</div> : null}
      </header>
      <div className={styles.body} aria-busy={busy || undefined}>
        {error ? <p className={styles.warning}>{error}</p> : null}
        {children}
      </div>
      {note ? <p className={styles.note}>{note}</p> : null}
    </section>
  );
}
