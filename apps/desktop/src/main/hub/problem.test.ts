import { describe, expect, it } from 'vitest';
import { hubProblem, type HubAnswer } from './problem';

const answer = (code: string | null = null, limit: string | null = null): HubAnswer => ({
  code,
  limit,
});

describe('hubProblem', () => {
  it('has nothing to say when a request worked', () => {
    expect(hubProblem(200, answer(), false)).toBeNull();
    expect(hubProblem(206, answer(), true)).toBeNull();
  });

  it('does not ask for a token when the repository may not exist', () => {
    expect(hubProblem(401, answer(), false)).toMatch(
      /^There is no public repository with this name/,
    );
    expect(hubProblem(404, answer('RepoNotFound'), true)).toBe('Not found on the Hugging Face Hub');
  });

  it('tells gated repositories apart', () => {
    expect(hubProblem(401, answer('GatedRepo'), false)).toMatch(/gated.*add in Settings/);
    expect(hubProblem(403, answer('GatedRepo'), true)).toMatch(/token in Settings has no access/);
  });

  it('names a revision that is not there', () => {
    expect(hubProblem(404, answer('RevisionNotFound'), false)).toMatch(/no revision/);
  });

  it('says how long the request limit lasts, and what raises it', () => {
    const limited = (limit: string | null, token = false) =>
      hubProblem(429, answer(null, limit), token);
    expect(limited('"api";r=0;t=130')).toMatch(/for 3 minutes\. A Hugging Face token/);
    expect(limited('"api";r=0;t=60', true)).toMatch(/for a minute$/);
    expect(limited('"api";r=0;t=12', true)).toMatch(/for 12 seconds$/);
    expect(limited(null, true)).toMatch(/for now$/);
  });

  it('does not blame the user when the Hub is down', () => {
    expect(hubProblem(503, answer(), false)).toMatch(/not working right now \(status 503\)/);
  });
});
