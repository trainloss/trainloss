/**
 * Layout for generated Python, so it reads as if Ruff or Black had formatted it: lines
 * at most PYTHON_WIDTH long, and imports sorted and grouped as isort groups them.
 */

/** The line length the generated code keeps to, and that its pyproject.toml sets. */
export const PYTHON_WIDTH = 100;

const OPENERS = '([{';
const CLOSERS = ')]}';

/**
 * Each bracket's position mapped to its partner's, with brackets inside strings left
 * out. Null for a line with a comment or unbalanced brackets, which is left as it is.
 */
function bracketPairs(text: string): Map<number, number> | null {
  const open: number[] = [];
  const pairs = new Map<number, number>();
  let quote: string | null = null;
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at]!;
    if (quote) {
      if (char === '\\') at += 1;
      else if (char === quote) quote = null;
    } else if (char === '"' || char === "'") quote = char;
    else if (char === '#') return null;
    else if (OPENERS.includes(char)) open.push(at);
    else if (CLOSERS.includes(char)) {
      const start = open.pop();
      if (start === undefined) return null;
      pairs.set(start, at);
      pairs.set(at, start);
    }
  }
  return open.length || quote ? null : pairs;
}

/** The items of a bracket's contents, split at its own commas. */
function topLevelItems(text: string): string[] {
  const items: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let start = 0;
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at]!;
    if (quote) {
      if (char === '\\') at += 1;
      else if (char === quote) quote = null;
    } else if (char === '"' || char === "'") quote = char;
    else if (OPENERS.includes(char)) depth += 1;
    else if (CLOSERS.includes(char)) depth -= 1;
    else if (char === ',' && depth === 0) {
      items.push(text.slice(start, at).trim());
      start = at + 1;
    }
  }
  const last = text.slice(start).trim();
  if (last) items.push(last);
  return items;
}

/**
 * One line split the way Black splits it: at the last bracket pair, with the contents on
 * their own indented line when they fit there, or else one item a line with a trailing
 * comma, each item split again if it is still too long.
 */
function wrapLine(line: string, width: number): string[] {
  if (line.length <= width) return [line];
  const pairs = bracketPairs(line);
  if (!pairs) return [line];
  let close = -1;
  for (let at = line.length - 1; at >= 0 && close < 0; at -= 1)
    if (CLOSERS.includes(line[at]!) && pairs.has(at)) close = at;
  if (close < 0) return [line];
  const open = pairs.get(close)!;
  const body = line.slice(open + 1, close).trim();
  if (!body) return [line];
  const indent = ' '.repeat(line.length - line.trimStart().length);
  const inner = `${indent}    `;
  const head = line.slice(0, open + 1);
  const tail = `${indent}${line.slice(close)}`;
  const items = topLevelItems(body);
  if (items.length === 1) return [head, ...wrapLine(inner + items[0]!, width), tail];
  if (inner.length + body.length <= width) return [head, inner + body, tail];
  return [head, ...items.flatMap((item) => wrapLine(`${inner}${item},`, width)), tail];
}

/** Code with every line longer than `width` split at its brackets. */
export function wrapPython(code: string, width = PYTHON_WIDTH): string {
  return code
    .split('\n')
    .flatMap((line) => wrapLine(line, width))
    .join('\n');
}

/**
 * `name = "value"`, or, when that is too long, the string in parentheses as pieces Python
 * joins, broken after spaces and slashes. A Windows path is written with forward slashes.
 */
export function stringAssignment(name: string, value: string): string {
  const text = /^[a-z]:\\|^\\\\/i.test(value) ? value.replace(/\\/g, '/') : value;
  const line = `${name} = ${JSON.stringify(text)}`;
  if (line.length <= PYTHON_WIDTH) return line;
  const room = PYTHON_WIDTH - 4;
  const pieces: string[] = [];
  let piece = '';
  for (const part of text.split(/(?<=[ /])/)) {
    if (piece && JSON.stringify(piece + part).length > room) {
      pieces.push(piece);
      piece = '';
    }
    piece += part;
    // A part too long for a line of its own is cut where it must be.
    while (JSON.stringify(piece).length > room) {
      let cut = piece.length - 1;
      while (cut > 1 && JSON.stringify(piece.slice(0, cut)).length > room) cut -= 1;
      pieces.push(piece.slice(0, cut));
      piece = piece.slice(cut);
    }
  }
  if (piece) pieces.push(piece);
  return [`${name} = (`, ...pieces.map((part) => `    ${JSON.stringify(part)}`), ')'].join('\n');
}

/** isort's order inside one import: constants, then classes, then everything else. */
function memberRank(name: string): number {
  const bare = name.split(' as ')[0]!;
  if (bare.length > 1 && bare === bare.toUpperCase() && /[A-Z]/.test(bare)) return 0;
  if (/^[A-Z]/.test(bare)) return 1;
  return 2;
}

function compareMembers(a: string, b: string): number {
  const rank = memberRank(a) - memberRank(b);
  if (rank) return rank;
  const lower = a.toLowerCase().localeCompare(b.toLowerCase());
  return lower || (a < b ? -1 : a > b ? 1 : 0);
}

/** `from module import a, b`, sorted, and in parentheses one a line when too long. */
export function fromImport(module: string, names: readonly string[]): string {
  const sorted = [...new Set(names)].sort(compareMembers);
  const line = `from ${module} import ${sorted.join(', ')}`;
  if (line.length <= PYTHON_WIDTH) return line;
  return [`from ${module} import (`, ...sorted.map((name) => `    ${name},`), ')'].join('\n');
}

/**
 * Import groups (standard library, third party, the package's own), each sorted with
 * plain imports before `from` imports, and a blank line between groups.
 */
export function importBlock(...groups: readonly (readonly string[])[]): string {
  const moduleOf = (line: string) => line.split(/\s+/)[1]!.toLowerCase();
  return groups
    .filter((group) => group.length > 0)
    .map((group) => {
      const plain = group
        .filter((line) => line.startsWith('import '))
        .sort((a, b) => moduleOf(a).localeCompare(moduleOf(b)));
      const from = group
        .filter((line) => line.startsWith('from '))
        .sort((a, b) => moduleOf(a).localeCompare(moduleOf(b)));
      return [...plain, ...from].join('\n');
    })
    .join('\n\n');
}

/** The PyTorch imports a block of code uses, and only those: [standard, third party]. */
export function torchImports(code: string): { standard: string[]; third: string[] } {
  return {
    standard: /\bmath\./.test(code) ? ['import math'] : [],
    third: [
      ...(/\btorch\./.test(code) ? ['import torch'] : []),
      ...(/\bF\./.test(code) ? ['import torch.nn.functional as F'] : []),
      ...(/\bnn\./.test(code) ? ['from torch import nn'] : []),
    ],
  };
}
