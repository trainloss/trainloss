/** Servers of Hugging Face, which the main process loads pictures from. */
const ON_HUB = /^https:\/\/([\w-]+\.)*(huggingface\.co|hf\.co)\//;

/** The rest of an address does not matter for finding a file beside another. */
const SOMEWHERE = 'https://hub.invalid';

/**
 * Where a card's picture is: a full address on the Hub, or the path there of a file in the
 * repository, whose own files are under `files`.
 */
export function cardPicture(source: string, files: string): string | null {
  if (/^(https?:)?\/\//i.test(source)) {
    const address = source.replace(/^\/\//, 'https://').replace(/\/blob\//, '/resolve/');
    return ON_HUB.test(address) ? address : null;
  }
  try {
    const { pathname } = new URL(source, `${SOMEWHERE}${files}`);
    // Nothing outside the repository's own files.
    return pathname.startsWith(files) ? pathname : null;
  } catch {
    return null;
  }
}
