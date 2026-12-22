import { errorMessage, invoke } from '../../lib/bridge';
import { extension, joinPath } from '../../lib/paths';

const TYPES: Record<string, string> = {
  avif: 'image/avif',
  bmp: 'image/bmp',
  gif: 'image/gif',
  ico: 'image/x-icon',
  jpeg: 'image/jpeg',
  jpg: 'image/jpeg',
  png: 'image/png',
  svg: 'image/svg+xml',
  webp: 'image/webp',
};

/** The file a picture's address names, looked for in `folder` unless it is a full path. */
export function pictureFile(address: string, folder: string): string {
  let path = address.replace(/[?#].*$/, '');
  try {
    path = decodeURIComponent(path);
  } catch {
    // A name with a stray percent sign is taken as it is.
  }
  return path.startsWith('/') ? path : joinPath(folder, path);
}

/**
 * Loads the pictures that `root` names by file. One that cannot be shown says why in its
 * place. Returns a function that lets the loaded ones go.
 */
export function loadPictures(root: HTMLElement, folder: string | null): () => void {
  const urls: string[] = [];
  let live = true;
  for (const image of root.querySelectorAll<HTMLImageElement>('img[data-src]')) {
    const address = image.dataset['src']!;
    const fail = (reason: string) => {
      const note = document.createElement('span');
      note.dataset['missing'] = '';
      note.textContent = image.alt ? `${image.alt} (${reason})` : reason;
      image.replaceWith(note);
    };
    if (!folder) {
      fail(address);
      continue;
    }
    const path = pictureFile(address, folder);
    invoke('fs:readBytes', path)
      .then((bytes) => {
        if (!live) return;
        const type = TYPES[extension(path)];
        if (!type) return fail(`${address} is not a picture`);
        const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type }));
        urls.push(url);
        image.src = url;
      })
      .catch((error: unknown) => live && fail(errorMessage(error)));
  }
  return () => {
    live = false;
    for (const url of urls) URL.revokeObjectURL(url);
  };
}
