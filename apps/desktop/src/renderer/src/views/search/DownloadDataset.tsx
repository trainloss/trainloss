import { useState } from 'react';
import { licenseName, type HubDatasetDetails, type SubsetFiles } from '@shared/hub';
import { errorMessage, invoke } from '../../lib/bridge';
import { count, formatBytes } from '../../lib/format';
import { useWorkspace } from '../../state/workspace';
import { Button } from '../../ui/Button';
import { Dialog } from '../../ui/Dialog';
import { Select } from '../../ui/Select';
import { amountOf, usualChoice, type SplitChoice } from './amounts';
import styles from './DownloadDataset.module.css';
import { Failure, Waiting } from './parts';
import { useHub } from './useHub';
import { compact } from './words';

function SplitRow({
  choice,
  sizes,
  split,
  onChange,
}: {
  choice: SplitChoice;
  sizes: readonly number[];
  split: HubDatasetDetails['subsets'][number]['splits'][number] | undefined;
  onChange(change: Partial<SplitChoice>): void;
}) {
  const { bytes, rows, exact } = amountOf(choice, sizes, split);
  const several = sizes.length > 1;
  return (
    <li className={styles.split} data-taken={choice.taken || undefined}>
      <label>
        <input
          type="checkbox"
          checked={choice.taken}
          onChange={(event) => onChange({ taken: event.target.checked })}
        />
        <strong>{choice.name}</strong>
      </label>
      {several ? (
        <label className={styles.files}>
          <input
            type="number"
            aria-label={`Files of ${choice.name}`}
            min={1}
            max={sizes.length}
            value={choice.files}
            disabled={!choice.taken}
            onChange={(event) => {
              const files = Math.round(event.target.valueAsNumber);
              if (files >= 1) onChange({ files: Math.min(files, sizes.length) });
            }}
          />
          of {count(sizes.length)} files
        </label>
      ) : null}
      <span className={styles.amount}>
        {rows === null ? null : (
          <span>{exact ? `${count(rows)} rows` : `About ${compact(rows)} rows`}</span>
        )}
        <span>{formatBytes(bytes)}</span>
      </span>
    </li>
  );
}

/** Chooses which part of a dataset to download, how much of it, and where it goes. */
export function DownloadDataset({
  details,
  subset: firstSubset,
  onClose,
}: {
  details: HubDatasetDetails;
  subset: string;
  onClose(): void;
}) {
  const workspace = useWorkspace((state) => state.workspace);
  const [subset, setSubset] = useState(firstSubset);
  const [place, setPlace] = useState<'project' | 'choose'>(workspace ? 'project' : 'choose');
  const [changed, setChanged] = useState<{ files: SubsetFiles; splits: SplitChoice[] } | null>(
    null,
  );
  const [asking, setAsking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const answer = useHub(`files ${details.id} ${subset}`, () =>
    invoke('hub:files', details.id, subset),
  );
  const files = answer.value;
  // What was chosen counts for the subset it was chosen in.
  const splits =
    changed && changed.files === files ? changed.splits : usualChoice(files?.splits ?? []);
  const sizesOf = (name: string) => files?.splits.find((split) => split.name === name)?.files ?? [];
  const taken = splits.filter((split) => split.taken);
  const bytes = taken.reduce(
    (sum, choice) => sum + amountOf(choice, sizesOf(choice.name), undefined).bytes,
    0,
  );
  const fileCount = taken.reduce((sum, choice) => sum + choice.files, 0);
  const known = details.subsets.find(({ name }) => name === subset);

  const download = async () => {
    if (!taken.length || asking) return;
    setAsking(true);
    setProblem(null);
    try {
      const started = await invoke('hub:downloadDataset', {
        dataset: details.id,
        subset,
        splits: taken.map(({ name, files: wanted }) => ({
          name,
          files: wanted >= sizesOf(name).length ? null : wanted,
        })),
        place,
      });
      if (started) onClose();
    } catch (error) {
      setProblem(errorMessage(error));
    } finally {
      setAsking(false);
    }
  };

  return (
    <Dialog
      title={`Download ${details.id}`}
      subtitle={
        details.license ? `License: ${licenseName(details.license)}` : 'Its author gives no license'
      }
      onSubmit={() => void download()}
      onClose={onClose}
      footer={
        <>
          <span
            className={problem ? styles.problem : styles.total}
            role={problem ? 'alert' : undefined}
          >
            {problem ??
              (taken.length
                ? `${formatBytes(bytes)} in ${count(fileCount)} ${fileCount === 1 ? 'file' : 'files'}`
                : '')}
          </span>
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" variant="primary" disabled={!taken.length || asking}>
            {place === 'choose' ? 'Choose folder' : 'Download'}
          </Button>
        </>
      }
    >
      {details.subsets.length > 1 ? (
        <div className={styles.group}>
          <h3>Subset</h3>
          <Select
            label="Subset"
            value={subset}
            options={details.subsets.map(({ name }) => ({ value: name, label: name }))}
            onChange={setSubset}
          />
        </div>
      ) : null}
      <div className={styles.group}>
        <h3>Splits</h3>
        {answer.failure ? <Failure failure={answer.failure} onRetry={answer.retry} /> : null}
        {answer.loading ? <Waiting lines={3} label="Reading the files" /> : null}
        {files ? (
          <ul className={styles.splits}>
            {splits.map((choice) => (
              <SplitRow
                key={choice.name}
                choice={choice}
                sizes={sizesOf(choice.name)}
                split={known?.splits.find(({ name }) => name === choice.name)}
                onChange={(change) =>
                  setChanged({
                    files,
                    splits: splits.map((split) =>
                      split === choice ? { ...split, ...change } : split,
                    ),
                  })
                }
              />
            ))}
          </ul>
        ) : null}
        {details.partial ? (
          <p className={styles.note}>
            Hugging Face converted only the first part of this dataset to Parquet, which is what
            TrainLoss downloads.
          </p>
        ) : null}
      </div>
      {workspace ? (
        <fieldset className={styles.group}>
          <legend>Folder</legend>
          <label className={styles.place}>
            <input
              type="radio"
              name="place"
              checked={place === 'project'}
              onChange={() => setPlace('project')}
            />
            <span>
              The data folder of {workspace.name}
              <small>Git ignores what is downloaded there</small>
            </span>
          </label>
          <label className={styles.place}>
            <input
              type="radio"
              name="place"
              checked={place === 'choose'}
              onChange={() => setPlace('choose')}
            />
            <span>Another folder</span>
          </label>
        </fieldset>
      ) : null}
    </Dialog>
  );
}
