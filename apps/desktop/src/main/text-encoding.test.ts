import { describe, expect, it } from 'vitest';
import { decodeText, encodeText } from './text-encoding';

const roundTrip = (bytes: Buffer) => {
  const { text, encoding } = decodeText(bytes)!;
  return encodeText(text, encoding);
};

describe('decodeText', () => {
  it('reads UTF-8 with and without a mark', () => {
    expect(decodeText(Buffer.from('naïve 日本'))).toEqual({
      text: 'naïve 日本',
      encoding: 'utf-8',
    });
    expect(decodeText(Buffer.from('\ufeffid,name'))).toEqual({
      text: 'id,name',
      encoding: 'utf-8-bom',
    });
  });

  it('reads what older Windows programs write', () => {
    const bytes = Buffer.from([0x4a, 0x6f, 0x73, 0xe9, 0x20, 0x80, 0x35, 0x20, 0x93, 0x94]);
    expect(decodeText(bytes)).toEqual({ text: 'José €5 “”', encoding: 'windows-1252' });
  });

  it('reads UTF-16, which PowerShell writes', () => {
    const text = 'torch==2.9 é\r\n';
    const little = Buffer.from(`\ufeff${text}`, 'utf16le');
    expect(decodeText(little)).toEqual({ text, encoding: 'utf-16le' });
    expect(decodeText(Buffer.from(little).swap16())).toEqual({ text, encoding: 'utf-16be' });
  });

  it('refuses binary files', () => {
    expect(decodeText(Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x00, 0x00]))).toBeNull();
  });
});

describe('encodeText', () => {
  it('gives back every byte of a file that did not change', () => {
    const every = Buffer.from(Array.from({ length: 255 }, (_, index) => index + 1));
    expect(roundTrip(every)).toEqual(every);
    for (const text of ['a é 日本 😀\n', '\ufeffa é\n']) {
      expect(roundTrip(Buffer.from(text))).toEqual(Buffer.from(text));
      const wide = Buffer.from(`\ufeff${text}`, 'utf16le');
      expect(roundTrip(wide)).toEqual(wide);
    }
  });

  it('says when a character has no place in the encoding', () => {
    expect(encodeText('José €', 'windows-1252')).toEqual(
      Buffer.from([0x4a, 0x6f, 0x73, 0xe9, 0x20, 0x80]),
    );
    expect(encodeText('José 日本', 'windows-1252')).toBeNull();
    expect(encodeText('😀', 'windows-1252')).toBeNull();
  });
});
