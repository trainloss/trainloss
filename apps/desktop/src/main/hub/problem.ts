/** What a failed request to the Hugging Face Hub answered, apart from its status. */
export interface HubAnswer {
  /** The X-Error-Code header. */
  code: string | null;
  /** The RateLimit header, such as `"api";r=0;t=130`. */
  limit: string | null;
}

/** How long until the Hub takes requests again, in words, or null when it did not say. */
function untilReset(limit: string | null): string | null {
  const seconds = Number(/;\s*t=(\d+)/.exec(limit ?? '')?.[1]);
  if (!Number.isFinite(seconds)) return null;
  if (seconds < 60) return `${Math.max(1, seconds)} seconds`;
  const minutes = Math.ceil(seconds / 60);
  return minutes === 1 ? 'a minute' : `${minutes} minutes`;
}

/** Why the files of a repository whose author gives access by request cannot be read. */
export function gatedProblem(hasToken: boolean): string {
  return hasToken
    ? 'This repository is gated, and the Hugging Face token in Settings has no access to it'
    : 'This repository is gated. It needs the Hugging Face token of an account with access, which you can add in Settings';
}

/**
 * What went wrong with a request to the Hugging Face Hub, in words, or null when it worked.
 */
export function hubProblem(status: number, answer: HubAnswer, hasToken: boolean): string | null {
  if (status >= 200 && status < 300) return null;
  if (status === 401 || status === 403) {
    if (answer.code === 'GatedRepo') return gatedProblem(hasToken);
    // The Hub answers the same for a private repository and for one that does not exist.
    return hasToken
      ? 'The Hugging Face token in Settings can open no repository with this name'
      : 'There is no public repository with this name. A private one needs a Hugging Face token, which you can add in Settings';
  }
  if (status === 404) {
    return answer.code === 'RevisionNotFound'
      ? 'The repository has no revision with this name'
      : 'Not found on the Hugging Face Hub';
  }
  if (status === 429) {
    const wait = untilReset(answer.limit);
    return `The Hugging Face Hub takes no more requests from this connection ${wait ? `for ${wait}` : 'for now'}${hasToken ? '' : '. A Hugging Face token, added in Settings, raises the limit'}`;
  }
  if (status >= 500) return `The Hugging Face Hub is not working right now (status ${status})`;
  return `The Hugging Face Hub returned status ${status}`;
}
