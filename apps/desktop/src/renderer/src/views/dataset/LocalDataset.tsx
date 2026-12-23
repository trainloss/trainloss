import { LANDMARK_MODELS } from '@trainloss/models';
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { hubSource, parseModelSource } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { count, formatBytes } from '../../lib/format';
import { basename, relativeTo } from '../../lib/paths';
import { missingPackagesOf } from '../../state/engine';
import { followLibrary, useLibrary } from '../../state/library';
import { useTabScroll, useTabState } from '../../state/tab-memory';
import { InstallButton } from '../model/InstallButton';
import { Bars } from './Bars';
import { formatShare } from './composition';
import styles from './DatasetEditor.module.css';
import { LengthChart } from './LengthChart';
import {
  loadFields,
  loadRows,
  measuredRows,
  PROFILE_MEASURES,
  runProfile,
  type DatasetFields,
  type DatasetProfile,
  type FileRows,
  type ProfileMeasure,
} from './profile';
import { RowsTable } from './RowsTable';
import { useRows } from './useRows';
import { Select } from '../../ui/Select';
import { tip } from '../../ui/Tooltip';

interface Failure {
  message: string;
  missingPackages: string[];
}

function failure(error: unknown): Failure {
  return { message: errorMessage(error), missingPackages: missingPackagesOf(error) };
}

/** Models whose tokenizer can count tokens: ones on this computer, then landmarks. */
function useTokenizerChoices(): { value: string; label: string }[] {
  const models = useLibrary((state) => state.models);
  useEffect(followLibrary, []);
  return useMemo(() => {
    const here = models
      .filter(({ place }) => place !== 'recent')
      .map(({ source, name }) => ({ value: source, label: name }));
    const known = new Set(here.map(({ value }) => value));
    const landmarks = LANDMARK_MODELS.map((model) => ({
      value: hubSource(model.id),
      label: model.name,
    }));
    return [...here, ...landmarks.filter(({ value }) => !known.has(value))];
  }, [models]);
}

/** The rows of the dataset, one of its files at a time. */
function LocalRows({ path, attempt }: { path: string; attempt: number }) {
  const [file, setFile] = useTabState<string | null>('file', null);
  const rows = useRows<Failure>(JSON.stringify([path, file, attempt]), (offset, text) =>
    loadRows(path, file, offset, text).then(
      (value) => ({ ok: true as const, value }),
      (error: unknown) => ({ ok: false as const, failure: failure(error) }),
    ),
  );
  const [files, setFiles] = useState<string[]>([]);
  const page = rows.page as FileRows | null;
  if (page && page.files.length !== files.length) setFiles(page.files);
  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Rows</h3>
      <RowsTable
        rows={rows}
        searchable
        controls={
          files.length > 1 ? (
            <Select
              label="File"
              value={file ?? files[0]!}
              options={files.map((name) => ({ value: name, label: name }))}
              onChange={setFile}
            />
          ) : null
        }
      >
        {rows.failure ? (
          <p className={styles.note} role="alert">
            {rows.failure.message}
          </p>
        ) : null}
      </RowsTable>
    </section>
  );
}

export function LocalDataset({ path }: { path: string }) {
  const groupId = useId();
  const tokenizerId = useId();
  const [fields, setFields] = useTabState<DatasetFields | null>('fields', null);
  const [fieldsError, setFieldsError] = useState<Failure | null>(null);
  // Undefined until the user picks; then the first detected group field is used.
  const [groupChoice, setGroupChoice] = useTabState<string | null | undefined>('group', undefined);
  const [tokenizer, setTokenizer] = useTabState('tokenizer', '');
  const [attempt, setAttempt] = useState(0);
  // The last profile shows at once when the tab does, while the file is read again.
  const [result, setResult] = useTabState<{
    key: string;
    profile: DatasetProfile | null;
    error: Failure | null;
  } | null>('profile', null);
  const [measure, setMeasure] = useTabState<ProfileMeasure>('measure', 'characters');
  const page = useRef<HTMLDivElement>(null);
  useTabScroll(page);
  const tokenizers = useTokenizerChoices();

  useEffect(() => {
    let cancelled = false;
    loadFields(path).then(
      (detected) => {
        if (!cancelled) setFields(detected);
      },
      (error: unknown) => {
        if (!cancelled) setFieldsError(failure(error));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [path, attempt, setFields]);

  const groupField = groupChoice === undefined ? (fields?.groups[0]?.name ?? null) : groupChoice;
  const key = `${groupField ?? ''}|${tokenizer}|${attempt}`;
  useEffect(() => {
    if (!fields) return;
    let cancelled = false;
    const source = tokenizer ? parseModelSource(tokenizer) : null;
    runProfile(path, groupField, source as Record<string, string> | null).then(
      (profile) => {
        if (!cancelled) setResult({ key, profile, error: null });
      },
      (error: unknown) => {
        if (!cancelled) setResult({ key, profile: null, error: failure(error) });
      },
    );
    return () => {
      cancelled = true;
    };
    // The key covers the group field, the tokenizer and retries.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, fields, key]);

  const profile = result?.profile ?? null;
  const loading = Boolean(fields) && result?.key !== key;
  const error = fieldsError ?? result?.error ?? null;
  const shownMeasure = measure === 'tokens' && profile?.tokens === null ? 'characters' : measure;
  const rows = profile ? measuredRows(profile, shownMeasure) : [];
  const formatMeasure = (value: number) => count(value);

  return (
    <div ref={page} className={styles.page}>
      <header className={styles.header}>
        <h2 className={styles.title}>{basename(path)}</h2>
        {profile ? (
          <dl className={`${styles.facts} ${loading ? styles.stale : ''}`}>
            <div>
              <dt>Files</dt>
              <dd>{count(profile.fileCount)}</dd>
            </div>
            <div>
              <dt>Documents</dt>
              <dd>
                {count(profile.documents)}
                {profile.complete ? '' : ` (first ${count(profile.limit)})`}
              </dd>
            </div>
            <div>
              <dt>Characters</dt>
              <dd>{count(profile.characters)}</dd>
            </div>
            <div>
              <dt>UTF-8 size</dt>
              <dd>{formatBytes(profile.bytes)}</dd>
            </div>
            {profile.tokens !== null ? (
              <div>
                <dt>Tokens</dt>
                <dd>{count(profile.tokens)}</dd>
              </div>
            ) : null}
            <div>
              <dt>Text field</dt>
              <dd>{profile.textField}</dd>
            </div>
          </dl>
        ) : null}
        <div className={styles.controls}>
          <label className={styles.control} htmlFor={groupId}>
            Group by
            <select
              id={groupId}
              value={groupField ?? ''}
              disabled={!fields}
              onChange={(event) => setGroupChoice(event.target.value || null)}
            >
              <option value="">None</option>
              {fields?.groups.map((field) => (
                <option key={field.name} value={field.name}>
                  {field.name}
                </option>
              ))}
            </select>
          </label>
          <label className={styles.control} htmlFor={tokenizerId}>
            Tokenizer
            <select
              id={tokenizerId}
              value={tokenizer}
              disabled={!fields}
              onChange={(event) => setTokenizer(event.target.value)}
            >
              <option value="">None</option>
              {tokenizers.map((choice) => (
                <option key={choice.value} value={choice.value}>
                  {choice.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        {error ? (
          <div className={styles.error}>
            <p className={styles.note}>{error.message}</p>
            <InstallButton
              packages={error.missingPackages}
              onInstalled={() => {
                setFieldsError(null);
                setAttempt((value) => value + 1);
              }}
            />
          </div>
        ) : null}
        {!profile && !error ? <p className={styles.note}>Reading dataset</p> : null}
      </header>

      {/* A missing package is asked for once, above. */}
      {error?.missingPackages.length ? null : <LocalRows path={path} attempt={attempt} />}

      {profile ? (
        <div className={loading ? styles.stale : undefined}>
          {rows.length > 1 ? (
            <section className={styles.section}>
              <h3 className={styles.heading}>{profile.groupField}</h3>
              <div className={styles.measures} role="tablist" aria-label="Measure">
                {PROFILE_MEASURES.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    role="tab"
                    aria-selected={shownMeasure === option.id}
                    disabled={option.id === 'tokens' && profile.tokens === null}
                    onClick={() => setMeasure(option.id)}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
              <Bars
                label={`${PROFILE_MEASURES.find((option) => option.id === shownMeasure)?.label} by ${profile.groupField}`}
                rows={rows}
                format={formatMeasure}
              />
            </section>
          ) : null}

          <section className={styles.section}>
            <h3 className={styles.heading}>Document length</h3>
            <LengthChart edges={profile.lengths.edges} counts={profile.lengths.counts} />
          </section>

          {rows.length > 1 ? (
            <section className={styles.section}>
              <h3 className={styles.heading}>Groups</h3>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th scope="col">{profile.groupField}</th>
                    <th scope="col">Documents</th>
                    <th scope="col">Characters</th>
                    {profile.tokens !== null ? <th scope="col">Tokens</th> : null}
                    <th scope="col">Share of characters</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.groups.map((group) => (
                    <tr key={group.name}>
                      <th scope="row">{group.name}</th>
                      <td>{count(group.documents)}</td>
                      <td>{count(group.characters)}</td>
                      {profile.tokens !== null ? <td>{count(group.tokens ?? 0)}</td> : null}
                      <td>{formatShare(group.characters / (profile.characters || 1))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          ) : null}

          <section className={styles.section}>
            <h3 className={styles.heading}>Files</h3>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">File</th>
                  <th scope="col">Documents</th>
                  <th scope="col">Size on disk</th>
                </tr>
              </thead>
              <tbody>
                {profile.files.map((file) => (
                  <tr key={file.path}>
                    <th
                      scope="row"
                      {...tip(relativeTo(path, file.path) || basename(file.path), {
                        overflow: true,
                      })}
                    >
                      {relativeTo(path, file.path) || basename(file.path)}
                    </th>
                    <td>{count(file.documents)}</td>
                    <td>{formatBytes(file.size)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      ) : null}
    </div>
  );
}
