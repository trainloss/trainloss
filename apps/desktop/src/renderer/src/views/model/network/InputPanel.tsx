import {
  drawStrokes,
  renderScene,
  type DemoPreset,
  type NetworkDemo,
  type NetworkSpec,
  type Stroke,
} from '@trainloss/models';
import { Eraser, ImageUp, Save, Shuffle, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { useDraft } from '../../../lib/useDraft';
import { useSavedInputs, type SavedValue } from '../../../state/saved-inputs';
import { notify } from '../../../state/notifications';
import { IconButton } from '../../../ui/IconButton';
import { inputFamily, inputShape, presetValue, type InputValue } from './input';
import styles from './Network.module.css';

const PAD = 224;

/** A small picture of a preset for its chip. */
function Thumbnail({ preset }: { preset: DemoPreset }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    const size = 28;
    element.width = size;
    element.height = size;
    const image = context.createImageData(size, size);
    if (preset.kind === 'strokes') {
      const pixels = drawStrokes(preset.strokes, size);
      pixels.forEach((value, i) => {
        const level = 18 + value * 220;
        image.data.set([level, level + 6 * (1 - value), level + 14 * (1 - value), 255], i * 4);
      });
    } else if (preset.kind === 'scene') {
      const rgb = renderScene(preset.scene, size);
      const plane = size * size;
      for (let i = 0; i < plane; i += 1) {
        image.data.set(
          [rgb[i]! * 255, rgb[plane + i]! * 255, rgb[2 * plane + i]! * 255, 255],
          i * 4,
        );
      }
    }
    context.putImageData(image, 0, 0);
  }, [preset]);
  if (preset.kind === 'text') return null;
  return <canvas ref={canvas} className={styles.thumb} aria-hidden="true" />;
}

/** Freehand drawing, kept as strokes so it can be redrawn at any size. */
function DrawPad({ strokes, onChange }: { strokes: Stroke[]; onChange(strokes: Stroke[]): void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const current = useRef<[number, number][] | null>(null);
  const [drawing, setDrawing] = useDraft<Stroke[]>(strokes);

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    const scale = window.devicePixelRatio || 1;
    element.width = PAD * scale;
    element.height = PAD * scale;
    context.scale(scale, scale);
    context.fillStyle = '#0b0e13';
    context.fillRect(0, 0, PAD, PAD);
    context.strokeStyle = '#eaf7ff';
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.lineWidth = PAD * 0.1;
    for (const stroke of drawing) {
      context.beginPath();
      stroke.forEach(([x, y], index) => {
        if (index === 0) context.moveTo(x * PAD, y * PAD);
        else context.lineTo(x * PAD, y * PAD);
      });
      if (stroke.length === 1) context.lineTo(stroke[0]![0] * PAD + 0.1, stroke[0]![1] * PAD);
      context.stroke();
    }
  }, [drawing]);

  const point = (event: PointerEvent<HTMLCanvasElement>): [number, number] => {
    const rect = event.currentTarget.getBoundingClientRect();
    return [
      Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    ];
  };

  return (
    <canvas
      ref={canvas}
      className={styles.pad}
      style={{ width: PAD, height: PAD }}
      aria-label="Drawing area"
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        current.current = [point(event)];
        setDrawing([...drawing, current.current]);
      }}
      onPointerMove={(event) => {
        if (!current.current) return;
        const next = point(event);
        const last = current.current[current.current.length - 1]!;
        if (Math.hypot(next[0] - last[0], next[1] - last[1]) < 0.01) return;
        current.current.push(next);
        setDrawing([...drawing.slice(0, -1), current.current.slice()]);
      }}
      onPointerUp={() => {
        if (!current.current) return;
        const finished = [...drawing.slice(0, -1), current.current.slice()];
        current.current = null;
        setDrawing(finished);
        onChange(finished);
      }}
    />
  );
}

/** A grid of on/off cells, painted by dragging. */
function GridPad({
  size,
  cells,
  onChange,
}: {
  size: number;
  cells: Float32Array;
  onChange(cells: Float32Array): void;
}) {
  const [draft, setDraft] = useDraft(cells);
  const paint = useRef<number | null>(null);
  const cell = Math.floor(PAD / size);
  const set = (index: number) => {
    if (paint.current === null) return;
    setDraft((previous) => {
      if (previous[index] === paint.current) return previous;
      const next = previous.slice();
      next[index] = paint.current!;
      return next;
    });
  };
  return (
    <div
      className={styles.cells}
      style={{ gridTemplateColumns: `repeat(${size}, ${cell}px)` }}
      role="grid"
      aria-label="Photocells"
      onPointerLeave={() => {
        if (paint.current !== null) {
          paint.current = null;
          onChange(draft);
        }
      }}
      onPointerUp={() => {
        paint.current = null;
        onChange(draft);
      }}
    >
      {Array.from(draft, (value, index) => (
        <span
          key={index}
          role="gridcell"
          aria-selected={value > 0.5}
          className={styles.photocell}
          style={{ width: cell, height: cell }}
          onPointerDown={(event) => {
            event.preventDefault();
            paint.current = value > 0.5 ? 0 : 1;
            set(index);
          }}
          onPointerEnter={() => set(index)}
        />
      ))}
    </div>
  );
}

const COLORS = ['#f2f2ee', '#1a1a1e', '#dc2f2f', '#f2b632', '#2f9e44', '#2f6fdc', '#8e44ad'];

/** A color picture: painted, or opened from a file and cropped to the network's size. */
function ImagePad({
  size,
  rgb,
  onChange,
}: {
  size: number;
  rgb: Float32Array;
  onChange(rgb: Float32Array): void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const [color, setColor] = useState(COLORS[2]!);
  const [brush, setBrush] = useState(0.06);
  const drawing = useRef(false);
  const last = useRef<[number, number] | null>(null);

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    element.width = size;
    element.height = size;
    const image = context.createImageData(size, size);
    const plane = size * size;
    for (let i = 0; i < plane; i += 1) {
      image.data.set([rgb[i]! * 255, rgb[plane + i]! * 255, rgb[2 * plane + i]! * 255, 255], i * 4);
    }
    context.putImageData(image, 0, 0);
  }, [rgb, size]);

  const read = () => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const data = context.getImageData(0, 0, size, size).data;
    const plane = size * size;
    const next = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i += 1) {
      next[i] = data[i * 4]! / 255;
      next[plane + i] = data[i * 4 + 1]! / 255;
      next[2 * plane + i] = data[i * 4 + 2]! / 255;
    }
    onChange(next);
  };

  const stroke = (event: PointerEvent<HTMLCanvasElement>) => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * size;
    const y = ((event.clientY - rect.top) / rect.height) * size;
    context.strokeStyle = color;
    context.lineWidth = brush * size;
    context.lineCap = 'round';
    context.beginPath();
    const [fromX, fromY] = last.current ?? [x, y];
    context.moveTo(fromX, fromY);
    context.lineTo(x + 0.01, y);
    context.stroke();
    last.current = [x, y];
  };

  return (
    <div className={styles.imagePad}>
      <canvas
        ref={canvas}
        className={styles.pad}
        style={{ width: PAD, height: PAD }}
        aria-label="Picture"
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          drawing.current = true;
          last.current = null;
          stroke(event);
        }}
        onPointerMove={(event) => {
          if (drawing.current) stroke(event);
        }}
        onPointerUp={() => {
          drawing.current = false;
          last.current = null;
          read();
        }}
      />
      <div className={styles.palette}>
        {COLORS.map((swatch) => (
          <button
            key={swatch}
            type="button"
            className={styles.swatchButton}
            style={{ background: swatch }}
            aria-label={`Paint with ${swatch}`}
            aria-pressed={swatch === color}
            onClick={() => setColor(swatch)}
          />
        ))}
        <label className={styles.brush}>
          Brush
          <input
            type="range"
            min={0.02}
            max={0.2}
            step={0.01}
            value={brush}
            onChange={(event) => setBrush(Number(event.target.value))}
          />
        </label>
        <IconButton label="Open an image file" size="sm" onClick={() => file.current?.click()}>
          <ImageUp size={14} strokeWidth={1.8} />
        </IconButton>
        <input
          ref={file}
          type="file"
          accept="image/*"
          hidden
          onChange={async (event) => {
            const chosen = event.target.files?.[0];
            event.target.value = '';
            if (!chosen) return;
            try {
              const bitmap = await createImageBitmap(chosen);
              const context = canvas.current?.getContext('2d');
              if (!context) return;
              // Center crop to a square, as ImageNet models were evaluated.
              const side = Math.min(bitmap.width, bitmap.height);
              context.drawImage(
                bitmap,
                (bitmap.width - side) / 2,
                (bitmap.height - side) / 2,
                side,
                side,
                0,
                0,
                size,
                size,
              );
              bitmap.close();
              read();
            } catch {
              notify('That file could not be read as an image', 'error');
            }
          }}
        />
      </div>
    </div>
  );
}

function savedFromValue(value: InputValue): SavedValue | null {
  switch (value.kind) {
    case 'strokes':
      return { kind: 'strokes', strokes: value.strokes };
    case 'grid':
      return { kind: 'grid', size: value.size, cells: Array.from(value.cells) };
    case 'image': {
      // Stored as 8-bit values in base64 to keep local storage small.
      const bytes = Uint8Array.from(value.rgb, (channel) => Math.round(channel * 255));
      let text = '';
      for (const byte of bytes) text += String.fromCharCode(byte);
      return { kind: 'image', size: value.size, data: btoa(text) };
    }
    case 'text':
      return { kind: 'text', text: value.text, target: value.target };
    case 'vector':
      return null;
  }
}

export function valueFromSaved(saved: SavedValue): InputValue {
  switch (saved.kind) {
    case 'strokes':
      return { kind: 'strokes', strokes: saved.strokes };
    case 'grid':
      return { kind: 'grid', size: saved.size, cells: Float32Array.from(saved.cells) };
    case 'image': {
      const text = atob(saved.data);
      return {
        kind: 'image',
        size: saved.size,
        rgb: Float32Array.from(text, (char) => char.charCodeAt(0) / 255),
      };
    }
    case 'text':
      return { kind: 'text', text: saved.text, target: saved.target ?? '', position: 0 };
  }
}

interface Props {
  demo: NetworkDemo;
  spec: NetworkSpec;
  value: InputValue;
  letters: string[] | null;
  onChange(value: InputValue): void;
}

/** The input to the pass: presets, the reader's own inputs and an editor for them. */
export function InputPanel({ demo, spec, value, letters, onChange }: Props) {
  const family = inputFamily(demo, spec);
  // The selector returns the stored array itself; filtering it there would make a new
  // array on every read and loop the store subscription.
  const items = useSavedInputs((state) => state.items);
  const saved = useMemo(() => items.filter((item) => item.family === family), [items, family]);
  const save = useSavedInputs((state) => state.save);
  const remove = useSavedInputs((state) => state.remove);
  const [name, setName] = useState('');
  const shape = inputShape(spec);
  const size = shape?.[1] ?? 20;
  const kind = demo.input.kind;

  return (
    <section className={styles.inputPanel} aria-label="Input">
      <header className={styles.panelHeader}>
        <h3>Input</h3>
        <p>{demo.about}</p>
      </header>

      {demo.presets.length ? (
        <div className={styles.presets} role="list" aria-label="Examples">
          {demo.presets.map((preset) => (
            <button
              key={preset.name}
              type="button"
              role="listitem"
              className={styles.preset}
              onClick={() => onChange(presetValue(preset, demo, spec))}
            >
              <Thumbnail preset={preset} />
              <span>{preset.name}</span>
            </button>
          ))}
        </div>
      ) : null}

      {saved.length ? (
        <div className={styles.presets} role="list" aria-label="Your inputs">
          {saved.map((item) => (
            <span key={item.id} role="listitem" className={styles.saved}>
              <button
                type="button"
                className={styles.preset}
                onClick={() => onChange(valueFromSaved(item.value))}
              >
                <span>{item.name}</span>
              </button>
              <IconButton label={`Delete ${item.name}`} size="sm" onClick={() => remove(item.id)}>
                <X size={12} strokeWidth={2} />
              </IconButton>
            </span>
          ))}
        </div>
      ) : null}

      <div className={styles.editor}>
        {kind === 'digit' && value.kind === 'strokes' ? (
          <DrawPad
            strokes={value.strokes}
            onChange={(strokes) => onChange({ kind: 'strokes', strokes })}
          />
        ) : null}
        {kind === 'photocells' && value.kind === 'grid' ? (
          <GridPad
            size={value.size}
            cells={value.cells}
            onChange={(cells) => onChange({ ...value, cells })}
          />
        ) : null}
        {kind === 'image' && value.kind === 'image' ? (
          <ImagePad
            size={value.size}
            rgb={value.rgb}
            onChange={(rgb) => onChange({ ...value, rgb })}
          />
        ) : null}
        {(kind === 'letters' || kind === 'sentences') && value.kind === 'text' ? (
          <div className={styles.textInputs}>
            <label>
              <span>{kind === 'letters' ? 'Text' : 'Sentence'}</span>
              <input
                className={styles.textField}
                value={value.text}
                spellCheck={false}
                placeholder={kind === 'letters' ? 'Type a word' : 'Type a sentence'}
                onChange={(event) => onChange({ ...value, text: event.target.value, position: 0 })}
              />
            </label>
            {kind === 'sentences' && demo.input.target ? (
              <label>
                <span>{demo.input.target}</span>
                <input
                  className={styles.textField}
                  value={value.target}
                  spellCheck={false}
                  placeholder="Its translation"
                  onChange={(event) => onChange({ ...value, target: event.target.value })}
                />
              </label>
            ) : null}
            {kind === 'letters' ? (
              <div className={styles.letterRow} role="radiogroup" aria-label="Middle letter">
                {Array.from(value.text || ' ', (char, index) => (
                  <button
                    key={index}
                    type="button"
                    role="radio"
                    aria-checked={index === value.position}
                    className={styles.letter}
                    onClick={() => onChange({ ...value, position: index })}
                  >
                    {char === ' ' ? '␣' : char}
                  </button>
                ))}
              </div>
            ) : null}
            {letters ? (
              <p className={styles.window}>
                Window:{' '}
                {letters.map((letter, index) => (
                  <span key={index} data-center={index === 3 || undefined}>
                    {letter === ' ' ? '␣' : letter}
                  </span>
                ))}
              </p>
            ) : null}
          </div>
        ) : null}
        {kind === 'vector' ? (
          <p className={styles.muted}>
            {size} random values between −1 and 1.{' '}
            <IconButton
              label="New values"
              size="sm"
              onClick={() =>
                onChange({ kind: 'vector', seed: (value.kind === 'vector' ? value.seed : 1) + 1 })
              }
            >
              <Shuffle size={13} strokeWidth={1.8} />
            </IconButton>
          </p>
        ) : null}
      </div>

      <div className={styles.inputActions}>
        {kind === 'digit' ? (
          <IconButton
            label="Clear the drawing"
            size="sm"
            onClick={() => onChange({ kind: 'strokes', strokes: [] })}
          >
            <Eraser size={14} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        {kind === 'photocells' && value.kind === 'grid' ? (
          <IconButton
            label="Clear the photocells"
            size="sm"
            onClick={() => onChange({ ...value, cells: new Float32Array(value.cells.length) })}
          >
            <Eraser size={14} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        {kind !== 'vector' ? (
          <form
            className={styles.saveForm}
            onSubmit={(event) => {
              event.preventDefault();
              const stored = savedFromValue(value);
              const label = name.trim();
              if (!stored || !label) return;
              save(family, label, stored);
              setName('');
              notify(`Saved “${label}”`);
            }}
          >
            <input
              className={styles.textField}
              value={name}
              placeholder="Name this input"
              aria-label="Name for the saved input"
              onChange={(event) => setName(event.target.value)}
            />
            <IconButton label="Save this input" size="sm" type="submit" disabled={!name.trim()}>
              <Save size={14} strokeWidth={1.8} />
            </IconButton>
          </form>
        ) : null}
      </div>
    </section>
  );
}
