import { ArrowLeft, ChevronRight, Info, ZoomIn } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { tip } from '../../../ui/Tooltip';
import type { Calc, Line, Piece, Step } from './plain';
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

/** A row of the list: one step, or a run of steps of one group, such as a model's layers. */
type Row = { kind: 'step'; index: number } | { kind: 'group'; name: string; indices: number[] };

function rowsOf<Z>(steps: Step<Z>[]): Row[] {
  const rows: Row[] = [];
  steps.forEach((step, index) => {
    const name = step.group?.name;
    const last = rows[rows.length - 1];
    if (name === undefined) rows.push({ kind: 'step', index });
    else if (last?.kind === 'group' && last.name === name) last.indices.push(index);
    else rows.push({ kind: 'group', name, indices: [index] });
  });
  return rows.map((row) =>
    row.kind === 'group' && row.indices.length === 1
      ? { kind: 'step', index: row.indices[0]! }
      : row,
  );
}

/**
 * A calculation as plain math: the input, each step with its numbers put in, and the
 * output. The current step is written out; the others show their titles. Steps of one
 * group, such as a model's layers, share a row with a button for each. Clicking a step
 * goes to it and says why it is done and the rule it applies.
 */
export function PlainCalcView<Z>({
  calc,
  current,
  onStep,
  onOpen,
  captions = null,
  groupCaptions = null,
}: {
  calc: Calc<Z>;
  /** The step being looked at, or -1 for none. */
  current: number;
  onStep(index: number): void;
  onOpen(target: Z): void;
  /** A short note after each step's title, such as how many heads are switched off. */
  captions?: (string | null)[] | null;
  /** A short note after a group's name, by the group's name. */
  groupCaptions?: Record<string, string | null> | null;
}) {
  const [explained, setExplained] = useState<number | null>(null);
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    const item = list.current?.querySelector<HTMLElement>('[data-current]');
    item?.scrollIntoView({ block: 'nearest' });
  }, [current, calc]);

  const choose = (index: number) => {
    if (index !== current) {
      setExplained(index);
      onStep(index);
    } else setExplained(explained === index ? null : index);
  };
  const zoom = (step: Step<Z>) =>
    step.open ? (
      <button
        type="button"
        className={styles.zoom}
        aria-label={`Zoom into ${step.open.label}`}
        onClick={() => onOpen(step.open!.target)}
      >
        <ZoomIn size={12} strokeWidth={1.8} />
        Zoom in
      </button>
    ) : null;
  const body = (step: Step<Z>, index: number) => (
    <>
      <Lines lines={step.lines} onOpen={onOpen} />
      {explained === index ? (
        <div className={styles.why}>
          <p>{step.why}</p>
          <p className={styles.formula}>{step.formula}</p>
        </div>
      ) : null}
    </>
  );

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
        {rowsOf(calc.steps).map((row) => {
          if (row.kind === 'step') {
            const { index } = row;
            const step = calc.steps[index]!;
            const isCurrent = index === current;
            return (
              <li key={index} className={styles.step} data-current={isCurrent || undefined}>
                <div className={styles.head}>
                  <button
                    type="button"
                    className={styles.stepButton}
                    aria-expanded={isCurrent && explained === index}
                    onClick={() => choose(index)}
                  >
                    <span className={styles.stepNo}>Step {index + 1}</span>
                    <span className={styles.stepTitle}>{step.title}</span>
                    {captions?.[index] ? (
                      <span className={styles.caption}>{captions[index]}</span>
                    ) : null}
                  </button>
                  {zoom(step)}
                </div>
                {isCurrent ? body(step, index) : null}
              </li>
            );
          }
          const first = row.indices[0]!;
          const last = row.indices[row.indices.length - 1]!;
          const open = row.indices.includes(current) ? calc.steps[current]! : null;
          const note = groupCaptions?.[row.name];
          const valueName = row.indices
            .map((index) => calc.steps[index]!.group?.valueName)
            .find((name) => name !== undefined);
          return (
            <li key={first} className={styles.step} data-current={open ? true : undefined}>
              <div className={styles.head}>
                <div className={styles.group}>
                  <span className={styles.stepNo}>
                    Steps {first + 1}–{last + 1}
                  </span>
                  <span className={styles.stepTitle}>{row.name}</span>
                  {note ? <span className={styles.caption}>{note}</span> : null}
                  <span
                    className={styles.members}
                    role="group"
                    aria-label={row.name}
                    data-valued={valueName ? true : undefined}
                  >
                    {valueName ? (
                      <span className={styles.legend} aria-hidden="true">
                        <span className={styles.value}>{valueName}</span>
                      </span>
                    ) : null}
                    {row.indices.map((index) => {
                      const step = calc.steps[index]!;
                      const { label, value } = step.group!;
                      const caption = captions?.[index] ?? null;
                      const isCurrent = index === current;
                      const said = [
                        step.title,
                        caption,
                        value === undefined ? null : `${valueName ?? ''} ${value}`.trim(),
                      ];
                      return (
                        <span key={index} className={styles.column}>
                          <button
                            type="button"
                            className={styles.member}
                            aria-label={said.filter(Boolean).join(', ')}
                            aria-current={isCurrent ? 'step' : undefined}
                            aria-expanded={isCurrent ? explained === index : undefined}
                            data-noted={caption ? true : undefined}
                            onClick={() => choose(index)}
                          >
                            {label}
                          </button>
                          {value === undefined ? null : (
                            <span className={styles.value} aria-hidden="true">
                              {value}
                            </span>
                          )}
                        </span>
                      );
                    })}
                  </span>
                </div>
                {open ? zoom(open) : null}
              </div>
              {open ? body(open, current) : null}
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
