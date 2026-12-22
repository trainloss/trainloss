/**
 * What went wrong with a request to the Hugging Face Hub, in words, or null when it worked.
 * `code` is the answer's X-Error-Code header.
 */
export function hubProblem(status: number, code: string | null, hasToken: boolean): string | null {
  if (status >= 200 && status < 300) return null;
  if (status === 401 || status === 403) {
    if (code === 'GatedRepo') {
      return hasToken
        ? 'This repository is gated, and the Hugging Face token in Settings has no access to it'
        : 'This repository is gated. It needs the Hugging Face token of an account with access, which you can add in Settings';
    }
    // The Hub answers the same for a private repository and for one that does not exist.
    return hasToken
      ? 'The Hugging Face token in Settings can open no repository with this name'
      : 'There is no public repository with this name. A private one needs a Hugging Face token, which you can add in Settings';
  }
  if (status === 404) {
    return code === 'RevisionNotFound'
      ? 'The repository has no revision with this name'
      : 'Not found on the Hugging Face Hub';
  }
  return `The Hugging Face Hub returned status ${status}`;
}
