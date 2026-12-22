import { isUtf8 } from 'node:buffer';
import type { TextEncoding } from '@shared/ipc';

/**
 * Reads text files in the encodings programs still write, and writes them back the same
 * way. Every byte of a file that is opened and saved unchanged stays as it was.
 */

const UTF8_BOM = Buffer.from([0xef, 0xbb, 0xbf]);
const UTF16LE_BOM = Buffer.from([0xff, 0xfe]);
const UTF16BE_BOM = Buffer.from([0xfe, 0xff]);

/** A file with a zero byte this early is not text, unless it is marked as UTF-16. */
const BINARY_CHECK_BYTES = 8192;

/** The characters Windows-1252 has at 0x80 to 0x9f, where Latin-1 has control codes. */
const WINDOWS_1252 = '€\u0081‚ƒ„…†‡ˆ‰Š‹Œ\u008dŽ\u008f\u0090‘’“”•–—˜™š›œ\u009džŸ';

function startsWith(bytes: Buffer, mark: Buffer): boolean {
  return bytes.subarray(0, mark.length).equals(mark);
}

function fromWindows1252(bytes: Buffer): string {
  return bytes
    .toString('latin1')
    .replace(/[\u0080-\u009f]/g, (char) => WINDOWS_1252[char.charCodeAt(0) - 0x80]!);
}

/** Null when a character has no place in Windows-1252. */
function toWindows1252(text: string): Buffer | null {
  let fits = true;
  const mapped = text.replace(/[\u0080-\u009f\u0100-\uffff]/g, (char) => {
    const index = WINDOWS_1252.indexOf(char);
    if (index === -1) fits = false;
    return String.fromCharCode(0x80 + index);
  });
  return fits ? Buffer.from(mapped, 'latin1') : null;
}

/** A file's text and how it is stored, or null when the file is not text. */
export function decodeText(bytes: Buffer): { text: string; encoding: TextEncoding } | null {
  if (bytes.length % 2 === 0) {
    if (startsWith(bytes, UTF16LE_BOM)) {
      return { text: bytes.subarray(2).toString('utf16le'), encoding: 'utf-16le' };
    }
    if (startsWith(bytes, UTF16BE_BOM)) {
      const swapped = Buffer.from(bytes.subarray(2)).swap16();
      return { text: swapped.toString('utf16le'), encoding: 'utf-16be' };
    }
  }
  if (bytes.subarray(0, BINARY_CHECK_BYTES).includes(0)) return null;
  // What is not valid UTF-8 is most often from Windows, in the encoding of its older programs.
  if (!isUtf8(bytes)) return { text: fromWindows1252(bytes), encoding: 'windows-1252' };
  return startsWith(bytes, UTF8_BOM)
    ? { text: bytes.subarray(UTF8_BOM.length).toString('utf8'), encoding: 'utf-8-bom' }
    : { text: bytes.toString('utf8'), encoding: 'utf-8' };
}

/** The bytes of `text` in an encoding, or null when it has a character with no place there. */
export function encodeText(text: string, encoding: TextEncoding): Buffer | null {
  switch (encoding) {
    case 'utf-8':
      return Buffer.from(text, 'utf8');
    case 'utf-8-bom':
      return Buffer.concat([UTF8_BOM, Buffer.from(text, 'utf8')]);
    case 'utf-16le':
      return Buffer.concat([UTF16LE_BOM, Buffer.from(text, 'utf16le')]);
    case 'utf-16be':
      return Buffer.concat([UTF16BE_BOM, Buffer.from(text, 'utf16le').swap16()]);
    case 'windows-1252':
      return toWindows1252(text);
  }
}
