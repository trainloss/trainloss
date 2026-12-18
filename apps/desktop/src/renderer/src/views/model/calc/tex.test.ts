import { describe, expect, it } from 'vitest';
import {
  texChain,
  texNumber,
  texPercent,
  texSteps,
  texTerm,
  texText,
  texToken,
  texVector,
} from './tex';

describe('texText', () => {
  it('escapes the characters TeX treats specially', () => {
    expect(texText('a_b & 50%')).toBe('\\text{a\\_b \\& 50\\%}');
    expect(texText('x\\y')).toBe('\\text{x\\textbackslash{}y}');
  });

  it('shows spaces in tokens', () => {
    expect(texToken(' Paris')).toBe('\\text{“·Paris”}');
    expect(texToken('')).toBe('\\text{“∅”}');
  });
});

describe('texNumber', () => {
  it('keeps four significant digits and drops trailing zeros', () => {
    expect(texNumber(2.652)).toBe('2.652');
    expect(texNumber(0.5)).toBe('0.5');
    expect(texNumber(-1.23456)).toBe('-1.235');
    expect(texNumber(120)).toBe('120');
    expect(texNumber(0)).toBe('0');
  });

  it('writes very large and very small numbers with a power of ten', () => {
    expect(texNumber(123456)).toBe('1.235 \\times 10^{5}');
    expect(texNumber(0.00001234)).toBe('1.234 \\times 10^{-5}');
  });

  it('brackets negative terms', () => {
    expect(texTerm(-0.5)).toBe('(-0.5)');
    expect(texTerm(0.5)).toBe('0.5');
  });
});

describe('texVector', () => {
  it('shows the first numbers and an ellipsis for the rest', () => {
    expect(texVector([1, 2, 3, 4, 5], 576)).toBe(
      '\\left[\\,1,\\; 2,\\; 3,\\; 4,\\; \\dots\\,\\right]',
    );
    expect(texVector([1, 2], 2)).toBe('\\left[\\,1,\\; 2\\,\\right]');
  });
});

describe('texChain', () => {
  it('keeps a short sum on one line', () => {
    expect(texChain('s', ['1', '2'], '3')).toBe('s = 1 + 2 = 3');
  });

  it('breaks a long sum onto aligned lines', () => {
    expect(texChain('s', ['1', '2', '3', '4'], '10', { perLine: 2 })).toBe(
      '\\begin{aligned}s &= 1 + 2 \\\\ &\\quad + 3 + 4 \\\\ &= 10\\end{aligned}',
    );
  });

  it('carries commas and brackets across lines', () => {
    expect(
      texChain('y', ['1', '2', '3'], '3', {
        perLine: 2,
        joiner: ', ',
        open: '\\max\\{',
        close: '\\}',
      }),
    ).toBe('\\begin{aligned}y &= \\max\\{1, 2, \\\\ &\\quad 3\\} \\\\ &= 3\\end{aligned}');
  });
});

describe('texSteps', () => {
  it('writes each step of a calculation on its own line', () => {
    expect(texSteps('c', ['a + b', '1 + 2', '3'])).toBe(
      '\\begin{aligned}c &= a + b \\\\ &= 1 + 2 \\\\ &= 3\\end{aligned}',
    );
    expect(texSteps('c', ['3'])).toBe('c = 3');
  });
});

describe('texPercent', () => {
  it('rounds shares to a readable percentage', () => {
    expect(texPercent(0.2534)).toBe('25.3\\%');
    expect(texPercent(0.0312)).toBe('3.12\\%');
    expect(texPercent(0.0004)).toBe('0.04\\%');
    expect(texPercent(0.5)).toBe('50\\%');
  });
});
