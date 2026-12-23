import { stat } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { BrowserWindow, dialog, shell } from 'electron';
import {
  datasetDownloadId,
  isRepositoryId,
  modelDownloadId,
  type DatasetDownloadRequest,
  type Download,
  type SubsetFiles,
} from '@shared/hub';
import { broadcast } from '../broadcast';
import { downloadedDatasets, forgetDownload, recordDownload } from '../datasets';
import { inWords } from '../file-errors';
import { JsonStore } from '../json-store';
import { cacheFolder } from '../models/local';
import { isInside } from '../paths';
import { currentWorkspace } from '../workspace';
import {
  discardDatasetDownload,
  firstMissingFolder,
  freeDatasetFolder,
  planDatasetDownload,
  readSubsetFiles,
  safeName,
} from './dataset-download';
import { Downloads, type DownloadKey, type DownloadRequest } from './downloads';
import { hubClient, readDatasetDetails } from './index';
import { discardModelDownload, planModelDownload } from './model-download';

/** The folder of a project its datasets are downloaded to. */
export const DATA_FOLDER = 'data';

const inProject = (folder: string) => {
  const root = currentWorkspace()?.root;
  return Boolean(root && isInside(root, folder));
};

/** Whether a stored request still says everything a download needs. */
function isDownloadRequest(value: unknown): value is DownloadRequest {
  const request = value as DownloadRequest;
  if (!isRepositoryId(request?.repository)) return false;
  if (request.kind === 'model') return true;
  return request.kind === 'dataset' && typeof request.folder === 'string';
}

let shared: Downloads | null = null;

export function downloads(): Downloads {
  if (shared) return shared;
  const store = new JsonStore<{ unfinished: DownloadKey[] }>('downloads', { unfinished: [] });
  const client = hubClient();
  shared = new Downloads({
    client,
    plan: (request) =>
      request.kind === 'model'
        ? planModelDownload(request.repository, client)
        : planDatasetDownload(request, client, {
            inProject,
            record: ({ repository, subset, folder }, splits) =>
              recordDownload({ repository, subset, path: folder }, splits),
          }),
    discard: (request) =>
      request.kind === 'model'
        ? discardModelDownload(request.repository)
        : discardDatasetDownload(request),
    load: async () => {
      const { unfinished } = await store.read();
      return unfinished.filter(({ request }) => isDownloadRequest(request));
    },
    save: (unfinished) => store.write({ unfinished }),
    onChange: (list) => broadcast('hub:downloads', list),
  });
  return shared;
}

/** Downloads a model into the Hugging Face cache. */
export function downloadModel(repository: unknown): Download {
  if (!isRepositoryId(repository)) throw new Error('Not a Hugging Face repository');
  return downloads().start({
    id: modelDownloadId(repository),
    title: repository,
    request: { kind: 'model', repository },
  });
}

function checkRequest(value: unknown): DatasetDownloadRequest {
  const request = value as DatasetDownloadRequest;
  const valid =
    isRepositoryId(request?.dataset) &&
    typeof request.subset === 'string' &&
    (request.place === 'project' || request.place === 'choose') &&
    Array.isArray(request.splits) &&
    request.splits.length > 0 &&
    request.splits.every(
      ({ name, files }) =>
        typeof name === 'string' && (files === null || (Number.isInteger(files) && files > 0)),
    );
  if (!valid) throw new Error('Not a download');
  return request;
}

/** The folder datasets go to: the open project's own, or one the user chooses. */
async function parentFolder(place: DatasetDownloadRequest['place']): Promise<string | null> {
  if (place === 'project') {
    const root = currentWorkspace()?.root;
    if (!root) throw new Error('Open a folder to download the dataset into');
    return join(root, DATA_FOLDER);
  }
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions = {
    title: 'Choose where to keep the dataset',
    buttonLabel: 'Download here',
    properties: ['openDirectory', 'createDirectory'],
  };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  return result.canceled ? null : (result.filePaths[0] ?? null);
}

/** Downloads part of a dataset. Null when the user chose no folder. */
export async function downloadDataset(value: unknown): Promise<Download | null> {
  const { dataset, subset, splits, place } = checkRequest(value);
  const parent = await parentFolder(place);
  if (!parent) return null;
  const { subsets } = await readDatasetDetails(dataset);
  const several = subsets.length > 1;
  // What is here of the dataset already, whole or not: a subset gets its other splits
  // beside the ones it has, and another subset goes next to it.
  const unfinished = downloads()
    .requests()
    .flatMap((request) => (request.kind === 'dataset' ? [request] : []));
  const finished = (await downloadedDatasets()).map((entry) => ({
    ...entry,
    folder: entry.path,
    made: null,
  }));
  const here = [...unfinished, ...finished].filter(
    ({ repository, folder }) => repository === dataset && isInside(parent, folder),
  );
  const same = here.find((entry) => entry.subset === subset);
  const beside = here.find((entry) => several && basename(entry.folder) === safeName(entry.subset));
  const base = beside ? dirname(beside.folder) : await freeDatasetFolder(parent, dataset);
  const folder = same?.folder ?? (several ? join(base, safeName(subset)) : base);
  const [, name = dataset] = dataset.split('/');
  return downloads().start({
    id: datasetDownloadId(dataset, subset),
    title: several ? `${name} (${subset})` : name,
    request: {
      kind: 'dataset',
      repository: dataset,
      subset,
      splits,
      folder,
      made: same?.made ?? (await firstMissingFolder(folder)),
    },
  });
}

export async function subsetFiles(dataset: unknown, subset: unknown): Promise<SubsetFiles> {
  if (!isRepositoryId(dataset) || typeof subset !== 'string') throw new Error('Not a dataset');
  return readSubsetFiles(dataset, subset, hubClient());
}

async function toTrash(path: string, name: string): Promise<void> {
  try {
    await shell.trashItem(path);
  } catch (cause) {
    throw new Error(`${name} could not be moved. Another program may be using it`, { cause });
  }
}

/** Moves a downloaded model or dataset to the system's trash, where it can be brought back. */
export async function removeDownload(kind: unknown, id: unknown): Promise<void> {
  if (kind === 'model' && isRepositoryId(id)) {
    const folder = cacheFolder(id);
    await inWords(id, () => stat(folder));
    downloads().cancel(modelDownloadId(id));
    await toTrash(folder, id);
    return;
  }
  const dataset = (await downloadedDatasets()).find(({ path }) => path === id);
  if (kind !== 'dataset' || !dataset) throw new Error('TrainLoss did not download this');
  downloads().cancel(datasetDownloadId(dataset.repository, dataset.subset));
  await toTrash(dataset.path, basename(dataset.path));
  await forgetDownload(dataset.path);
}
