import { describe, expect, it } from 'vitest';
import { decodeFloat32 } from './binary';

describe('decodeFloat32', () => {
  it('reads little-endian floats', () => {
    const values = new Float32Array([1.5, -2, 0.25]);
    const base64 = btoa(String.fromCharCode(...new Uint8Array(values.buffer)));
    expect(Array.from(decodeFloat32(base64))).toEqual([1.5, -2, 0.25]);
  });
});
