import { findModels, networkSource, NETWORK_LANDMARKS, type FoundModel } from '@trainloss/models';
import { Boxes } from 'lucide-react';
import { useDeferredValue, useMemo } from 'react';
import { hubSource, notebookModelSource } from '@shared/models';
import { useEditors } from '../../state/editors';
import type { Cell } from '../notebook/nbformat';
import styles from './NotebookModel.module.css';
import { tip } from '../../ui/Tooltip';

/** The code of a notebook's code cells, without IPython magics and shell lines. */
export function cellsCode(cells: readonly Cell[]): string {
  return cells
    .filter((cell) => cell.type === 'code')
    .map((cell) =>
      cell.source
        .split('\n')
        .filter((line) => !/^\s*[%!]/.test(line))
        .join('\n'),
    )
    .join('\n\n');
}

function openFound(path: string, model: FoundModel): void {
  const source =
    model.kind === 'network'
      ? notebookModelSource(path, model.className)
      : model.kind === 'builtin'
        ? networkSource(model.id)
        : hubSource(model.repo);
  useEditors.getState().open({ kind: 'model', source });
}

function foundLabel(model: FoundModel): string {
  if (model.kind === 'network') return model.className;
  if (model.kind === 'builtin')
    return NETWORK_LANDMARKS.find((entry) => entry.id === model.id)?.name ?? model.id;
  return model.repo;
}

/**
 * Shown above a notebook or Python file that defines or loads a model: each one opens in
 * the model view, drawn and run with the code's own layer names.
 */
export function ModelBanner({ path, code }: { path: string; code: string }) {
  const deferred = useDeferredValue(code);
  const found = useMemo(() => {
    try {
      return findModels(deferred).filter((model) => model.kind !== 'network' || model.spec);
    } catch {
      return [];
    }
  }, [deferred]);
  if (!found.length) return null;
  return (
    <div className={styles.banner} role="region" aria-label="Models in this file">
      <Boxes size={14} strokeWidth={1.8} aria-hidden="true" />
      <span>
        {found.length === 1 ? 'This file has a model:' : `This file has ${found.length} models:`}
      </span>
      {found.map((model) => (
        <button
          key={`${model.kind}:${foundLabel(model)}`}
          type="button"
          className={styles.open}
          {...tip(
            model.kind === 'network' && model.error
              ? `Its layers do not fit together yet: ${model.error}`
              : null,
          )}
          onClick={() => openFound(path, model)}
        >
          {foundLabel(model)}
          {model.kind === 'network' && model.error ? ' (needs a look)' : ''}
        </button>
      ))}
    </div>
  );
}
