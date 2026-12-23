import {
  activationLabel,
  attentionLabel,
  formatParameters,
  type ArchitectureSpec,
} from '@trainloss/models';
import { Check, Download as DownloadIcon, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  licenseName,
  modelDownloadId,
  modelFit,
  taskName,
  type HubModel,
  type HubModelDetails,
  type ModelRelation,
} from '@shared/hub';
import { invoke } from '../../lib/bridge';
import { count, formatBytes } from '../../lib/format';
import { useDownloads } from '../../state/downloads';
import { useLibrary } from '../../state/library';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { DownloadProgress } from '../../workbench/DownloadProgress';
import { modelAbilities, readSpec } from './abilities';
import { Card } from './Card';
import { languageName } from './filters';
import { Links, removeFromDisk } from './links';
import { openHubModel } from './open';
import {
  Abilities,
  CopyButton,
  Facts,
  Failure,
  NeedsAccess,
  RepositoryName,
  RevealButton,
  Waiting,
  type DetailProps,
} from './parts';
import styles from './Search.module.css';
import { openSearch } from './store';
import { useHub } from './useHub';
import { compact, dayOf } from './words';

let memory: Promise<number> | null = null;

/** The computer's memory in bytes, or null until it is known. */
function useMemory(): number | null {
  const [bytes, setBytes] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    memory ??= invoke('app:info').then((info) => info.memory);
    memory.then(
      (value) => live && setBytes(value),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, []);
  return bytes;
}

const RELATIONS: Record<ModelRelation, string> = {
  finetune: 'Fine-tuned from',
  adapter: 'Adapter for',
  merge: 'Merged from',
  quantized: 'Quantized from',
};

/** How a model came from its base model. The Hub calls one with only an extra ONNX copy quantized. */
function relationLabel({ relation, quantized }: HubModelDetails): string {
  if (!relation || (relation === 'quantized' && !quantized)) return 'Based on';
  return RELATIONS[relation];
}

function architectureFacts(spec: ArchitectureSpec): [string, string][] {
  const heads =
    spec.kvHeads === spec.heads
      ? `${spec.heads} heads`
      : `${spec.heads} heads, ${spec.kvHeads} for keys and values`;
  return [
    ['Layers', count(spec.layers)],
    ['Width', count(spec.hiddenSize)],
    ['Attention', `${attentionLabel(spec)}, ${heads}`],
    ['MLP', `${activationLabel(spec)}, ${count(spec.intermediateSize)} wide`],
    ['Vocabulary', `${count(spec.vocabSize)} tokens`],
    ...(spec.contextLength
      ? ([['Context', `${count(spec.contextLength)} tokens`]] as [string, string][])
      : []),
  ];
}

function ModelActions({ id, details }: { id: string; details: HubModelDetails | null }) {
  const download = useDownloads((state) =>
    state.items.find((item) => item.id === modelDownloadId(id)),
  );
  const local = useLibrary((state) => state.models.find((model) => model.repository === id));
  const active = download && download.state !== 'done';
  const usable = !details || modelFit(details) !== 'closed' || Boolean(details.config);
  return (
    <>
      <div className={styles.actions}>
        <Button
          variant="primary"
          disabled={!usable || Boolean(details?.locked)}
          onClick={() => openHubModel(id)}
        >
          Open
        </Button>
        {local || active ? null : (
          <Button
            disabled={!details?.download || Boolean(details.locked)}
            onClick={() => invoke('hub:downloadModel', id).catch(notifyError)}
          >
            <DownloadIcon size={14} strokeWidth={1.8} />
            Download
            {details?.download ? (
              <span className={styles.size}>{formatBytes(details.download.bytes)}</span>
            ) : null}
          </Button>
        )}
        {local && !active ? (
          <span className={styles.here}>
            <Check size={14} strokeWidth={2.2} aria-hidden />
            Downloaded
          </span>
        ) : null}
        <span className={styles.icons}>
          <CopyButton text={id} label="Copy name" />
          {local ? <RevealButton path={local.path} /> : null}
          {local?.place === 'cache' && !active ? (
            <IconButton
              label="Remove from this computer"
              onClick={() => void removeFromDisk('model', id, id, local.bytes)}
            >
              <Trash2 size={14} strokeWidth={1.8} />
            </IconButton>
          ) : null}
        </span>
      </div>
      {active ? (
        <div className={styles.download}>
          <DownloadProgress download={download} />
        </div>
      ) : null}
    </>
  );
}

function FileList({ files }: { files: readonly { name: string; size: number }[] }) {
  const total = files.reduce((sum, file) => sum + file.size, 0);
  return (
    <details className={styles.files}>
      <summary>
        Files
        <span>
          {count(files.length)}, {formatBytes(total)}
        </span>
      </summary>
      <ul>
        {files.map((file) => (
          <li key={file.name}>
            <span>{file.name}</span>
            <span>{formatBytes(file.size)}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** A model on the Hub: what it is, what TrainLoss can do with it, and its card. */
export function HubModelView({ id, own, listed }: DetailProps<HubModel>) {
  const { value: details, failure, retry } = useHub(`model ${id}`, () => invoke('hub:model', id));
  const memoryBytes = useMemory();
  const spec = useMemo(() => readSpec(details?.config ?? null), [details]);
  const name = details?.id ?? id;
  const about = details ?? listed;
  return (
    <article className={styles.view}>
      <header className={styles.head}>
        <h2>
          <RepositoryName id={name} />
        </h2>
        {about ? (
          <p>
            {[
              about.task ? taskName(about.task) : null,
              about.updated ? `Updated ${dayOf(about.updated)}` : null,
            ]
              .filter(Boolean)
              .join(' · ')}
          </p>
        ) : null}
        <ModelActions id={name} details={details} />
      </header>
      {/* The results say it too when there is no connection. */}
      {failure && !(own && failure.kind === 'offline') ? (
        <Failure failure={failure} onRetry={retry} />
      ) : null}
      {failure && own ? (
        <section className={styles.section} aria-label="Facts">
          <Facts rows={own.rows} />
        </section>
      ) : null}
      {!details && !failure ? <Waiting lines={8} label="Reading the model" /> : null}
      {details ? (
        <>
          {details.locked ? (
            <NeedsAccess reason={details.locked} address={`https://huggingface.co/${name}`} />
          ) : (
            <section className={styles.section} aria-label="In TrainLoss">
              <h3 className={styles.heading}>In TrainLoss</h3>
              <Abilities rows={modelAbilities(details, spec, memoryBytes)} />
            </section>
          )}
          <section className={styles.section} aria-label="Facts">
            <Facts
              rows={[
                [
                  'Parameters',
                  details.parameters
                    ? `${count(details.parameters)} (${formatParameters(details.parameters)})`
                    : null,
                ],
                ['Type', details.type],
                ...(spec ? architectureFacts(spec) : []),
                [
                  'Weights',
                  details.bytes
                    ? [
                        formatBytes(details.bytes),
                        ...details.dtypes.slice(0, 2).map(([type]) => type),
                      ].join(', ')
                    : null,
                ],
                ['License', details.license ? licenseName(details.license) : 'Not given'],
                ['Languages', details.languages.slice(0, 6).map(languageName).join(', ')],
                ['Downloads in 30 days', compact(details.downloads)],
                ['Likes', compact(details.likes)],
              ]}
            />
            <Facts
              rows={[
                details.baseModels.length
                  ? [
                      relationLabel(details),
                      <Links key="base" ids={details.baseModels} kind="models" />,
                    ]
                  : null,
                details.datasets.length
                  ? ['Trained on', <Links key="data" ids={details.datasets} kind="datasets" />]
                  : null,
                details.papers.length
                  ? ['Papers', <Links key="papers" ids={details.papers} kind="papers" />]
                  : null,
              ]}
            />
            <button
              type="button"
              className={styles.more}
              onClick={() => openSearch({ kind: 'models', related: `base_model:${name}` })}
            >
              Models made from this one
            </button>
          </section>
          {details.files.length ? <FileList files={details.files} /> : null}
          <Card kind="model" id={name} revision={details.revision} />
        </>
      ) : null}
    </article>
  );
}
