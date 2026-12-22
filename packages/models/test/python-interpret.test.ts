import { describe, expect, it } from 'vitest';
import { Interpreter, type Value } from '../src/python/interpret';
import { parsePython } from '../src/python/syntax';

/** A value as plain data; what is not known becomes '?'. */
function data(value: Value | undefined): unknown {
  if (value?.kind === 'plain') return value.value;
  if (value?.kind === 'list') return value.items.map(data);
  if (value?.kind === 'dict') {
    return Object.fromEntries([...value.entries].map(([key, item]) => [key, data(item)]));
  }
  return '?';
}

/** Runs code and gives the value of `x`. */
function run(code: string): unknown {
  const interpreter = new Interpreter();
  interpreter.file(parsePython(code));
  return data(interpreter.globals.names.get('x'));
}

describe('Interpreter', () => {
  it('works out numbers, lists and words', () => {
    expect(run('x = [7 // 2, -7 % 3, 2 ** 3, 1 / 4, 5 > 3 >= 3]')).toEqual([3, 2, 8, 0.25, true]);
    expect(run('a = (1, 2, 3, 4)\nx = [a[:-1], a[1:], a[-1], a[::2], len(a)]')).toEqual([
      [1, 2, 3],
      [2, 3, 4],
      4,
      [1, 3],
      4,
    ]);
    expect(run('x = [2] + [1] * 2\nx += [5]\nx.append(6)')).toEqual([2, 1, 1, 5, 6]);
    expect(run('i = 2\nx = f"conv{i + 1}_{i}"')).toBe('conv3_2');
    expect(run('import math\nx = [int(math.sqrt(17)), max(2, 3), sum([1, 2])]')).toEqual([4, 3, 3]);
  });

  it('follows loops, tests and comprehensions', () => {
    expect(run('x = [a * b for a, b in zip([1, 2, 3], [4, 5, 6]) if a != 2]')).toEqual([4, 18]);
    expect(
      run('x = []\nfor i in range(6):\n  if i == 1: continue\n  if i == 4: break\n  x.append(i)'),
    ).toEqual([0, 2, 3]);
    expect(run('x = 1\nwhile x < 50: x *= 2')).toBe(64);
    expect(run('a, *b, c = range(5)\nx = {"a": a, "b": b, **{"c": c}}')).toEqual({
      a: 0,
      b: [1, 2, 3],
      c: 4,
    });
  });

  it('calls functions and classes', () => {
    expect(
      run('def f(a, b=2, *rest, c, **more): return [a, b, rest, c, more]\nx = f(1, c=3, d=4)'),
    ).toEqual([1, 2, [], 3, { d: 4 }]);
    expect(run('def add(n):\n  return lambda v: v + n\nx = add(2)(3)')).toBe(5);
    const classes = `
class Base:
    size = 4
    def __init__(self, n): self.n = n
    def twice(self): return self.n * 2
class Child(Base):
    def __init__(self, n):
        super().__init__(n + 1)
        self.m = self.twice()
    @property
    def total(self): return self.m + self.size
    @staticmethod
    def half(v): return v / 2
c = Child(2)
x = [c.n, c.m, c.total, Child.half(3), isinstance(c, Base)]
`;
    expect(run(classes)).toEqual([3, 6, 10, 1.5, true]);
  });

  it('fills in the settings of a dataclass', () => {
    const settings = `
from dataclasses import dataclass, field
@dataclass
class Settings:
    width: int
    depth: int = 2
    sizes: list = field(default_factory=lambda: [1, 2])
s = Settings(8, depth=3)
x = [s.width, s.depth, s.sizes]
`;
    expect(run(settings)).toEqual([8, 3, [1, 2]]);
  });

  it('goes on past what it cannot know', () => {
    expect(run('import data\nx = [data.size, data.load() + 1, 3]')).toEqual(['?', '?', 3]);
    // A test that is not known counts as true, unless that would leave the function.
    expect(run('def f(a):\n  if a > 1: return 1\n  return 2\nx = f(open("n"))')).toBe(2);
    expect(run('def f(a):\n  if a > 1: b = 1\n  else: b = 2\n  return b\nx = f(open("n"))')).toBe(
      1,
    );
    // A failed statement does not stop those after it.
    expect(run('def f(): raise ValueError\ny = f()\nx = 1')).toBe(1);
  });

  it('gives up on code that never ends', () => {
    expect(run('def f(n): return f(n + 1)\ny = f(0)\nx = 1')).toBe(1);
    expect(run('x = 1\nwhile True: x += 1')).toBeTypeOf('number');
    expect(run('x = 0\nfor i in range(10 ** 9): x += 1')).toBe(1);
  });
});
