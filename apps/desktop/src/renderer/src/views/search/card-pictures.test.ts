import { describe, expect, it } from 'vitest';
import { cardPicture } from './card-pictures';

const FILES = '/datasets/owner/name/resolve/main/';

describe('cardPicture', () => {
  it('finds a file beside the card', () => {
    expect(cardPicture('assets/plot.png', FILES)).toBe(`${FILES}assets/plot.png`);
    expect(cardPicture('./loss curve.png', FILES)).toBe(`${FILES}loss%20curve.png`);
  });

  it('takes full addresses on the Hub only', () => {
    expect(cardPicture('https://huggingface.co/a/b/blob/main/x.png', FILES)).toBe(
      'https://huggingface.co/a/b/resolve/main/x.png',
    );
    expect(cardPicture('//cdn-uploads.huggingface.co/x.png', FILES)).toBe(
      'https://cdn-uploads.huggingface.co/x.png',
    );
    expect(cardPicture('https://example.com/x.png', FILES)).toBeNull();
    expect(cardPicture('https://huggingface.co.example.com/x.png', FILES)).toBeNull();
  });

  it('stays inside the repository', () => {
    expect(cardPicture('../../../../api/whoami', FILES)).toBeNull();
    expect(cardPicture('/other/name/resolve/main/x.png', FILES)).toBeNull();
  });
});
