import { describe, expect, it } from 'vitest';
import { hubProblem } from './hub-problem';

describe('hubProblem', () => {
  it('has nothing to say when a request worked', () => {
    expect(hubProblem(200, null, false)).toBeNull();
    expect(hubProblem(206, null, true)).toBeNull();
  });

  it('does not ask for a token when the repository may not exist', () => {
    expect(hubProblem(401, null, false)).toMatch(/^There is no public repository with this name/);
    expect(hubProblem(404, 'RepoNotFound', true)).toBe('Not found on the Hugging Face Hub');
  });

  it('tells gated repositories apart', () => {
    expect(hubProblem(401, 'GatedRepo', false)).toMatch(/gated.*add in Settings/);
    expect(hubProblem(403, 'GatedRepo', true)).toMatch(/token in Settings has no access/);
  });

  it('names a revision that is not there', () => {
    expect(hubProblem(404, 'RevisionNotFound', false)).toMatch(/no revision/);
  });
});
