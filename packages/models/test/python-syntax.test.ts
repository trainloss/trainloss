import { describe, expect, it } from 'vitest';
import { parsePython, type Expression, type Statement } from '../src/python/syntax';

/** An expression written out with brackets, to see how it was read. */
function text(value: Expression | null): string {
  if (!value) return '';
  switch (value.kind) {
    case 'number':
      return String(value.value);
    case 'string':
      return JSON.stringify(value.value);
    case 'name':
      return value.name;
    case 'attribute':
      return `${text(value.object)}.${value.name}`;
    case 'call': {
      const keywords = value.keywords.map(({ name, value: set }) => `${name ?? '**'}=${text(set)}`);
      return `${text(value.callee)}(${[...value.args.map(text), ...keywords].join(', ')})`;
    }
    case 'index':
      return `${text(value.object)}[${text(value.index)}]`;
    case 'slice':
      return `${text(value.start)}:${text(value.stop)}${value.step ? `:${text(value.step)}` : ''}`;
    case 'list':
      return `[${value.items.map(text).join(', ')}]`;
    case 'dict':
      return `{${value.entries.map((entry) => `${text(entry.key)}: ${text(entry.value)}`).join(', ')}}`;
    case 'comprehension':
      return `[${value.key ? `${text(value.key)}: ` : ''}${text(value.value)}${value.clauses
        .map(
          (clause) =>
            ` for ${text(clause.target)} in ${text(clause.items)}${clause.tests
              .map((test) => ` if ${text(test)}`)
              .join('')}`,
        )
        .join('')}]`;
    case 'binary':
      return `(${text(value.left)} ${value.operator} ${text(value.right)})`;
    case 'unary':
      return `(${value.operator} ${text(value.value)})`;
    case 'choice':
      return `(${text(value.test)} ? ${text(value.yes)} : ${text(value.no)})`;
    case 'lambda':
      return `(${value.parameters.map((entry) => entry.name).join(', ')} => ${text(value.body)})`;
    case 'star':
      return `*${text(value.value)}`;
    case 'unknown':
      return '?';
  }
}

function read(source: string): string {
  const [first] = parsePython(source);
  if (first?.kind !== 'expression') throw new Error(`Not an expression: ${first?.kind}`);
  return text(first.value);
}

const kinds = (statements: Statement[]) => statements.map((statement) => statement.kind);

describe('parsePython', () => {
  it('reads operators in their order', () => {
    expect(read('1 + 2 * 3 ** 2 - -4')).toBe('((1 + (2 * (3 ** 2))) - (- 4))');
    expect(read('a // 2 % 3 @ b')).toBe('(((a // 2) % 3) @ b)');
    expect(read('not a and b or c')).toBe('(((not a) and b) or c)');
    expect(read('1 < x <= 3')).toBe('((1 < x) and (x <= 3))');
    expect(read('a is not None if b not in c else d')).toBe('((b not in c) ? (a is not None) : d)');
  });

  it('reads calls, indexes and collections', () => {
    expect(read('nn.Linear(a, b, *rest, bias=False, **more)(x)')).toBe(
      'nn.Linear(a, b, *rest, bias=False, **=more)(x)',
    );
    expect(read('x[:, None, 1:-1, ::2]')).toBe('x[[:, None, 1:(- 1), ::2]]');
    expect(read('{"a": 1, **b}')).toBe('{"a": 1, : b}');
    expect(read('(1,)')).toBe('[1]');
    expect(read('(1)')).toBe('1');
    expect(read('0x10 + 1_000 + .5 + 1e-3')).toBe('(((16 + 1000) + 0.5) + 0.001)');
  });

  it('reads comprehensions and lambdas', () => {
    expect(read('[f(a, b) for a, b in zip(x[:-1], x[1:]) if a if b]')).toBe(
      '[f(a, b) for [a, b] in zip(x[:(- 1)], x[1:]) if a if b]',
    );
    expect(read('sum(x for x in range(3))')).toBe('sum([x for x in range(3)])');
    expect(read('{k: v for k, v in d.items()}')).toBe('[k: v for [k, v] in d.items()]');
    expect(read('lambda x, y=1: x + y')).toBe('(x, y => (x + y))');
  });

  it('reads statements over several lines', () => {
    const [assign] = parsePython('a, b = c = f(\n    1,  # one\n\n    2,\n)\n');
    expect(assign).toMatchObject({ kind: 'assign', targets: [{ kind: 'list' }, { name: 'c' }] });
    expect(kinds(parsePython('x = 1; y += 2\nz: int = 3\nw: int\n'))).toEqual([
      'assign',
      'augment',
      'assign',
      'declare',
    ]);
    expect(kinds(parsePython('x = 1 + \\\n    2\ny = 3'))).toEqual(['assign', 'assign']);
  });

  it('nests blocks and keeps else with its if', () => {
    const [outer] = parsePython(
      'if a:\n    for x in y: go(x)\n\n    # note\n    z = 1\nelif b:\n    pass\nelse:\n    w = 2\n',
    );
    expect(outer?.kind === 'if' && kinds(outer.body)).toEqual(['for', 'assign']);
    const other = outer?.kind === 'if' ? outer.otherwise[0] : undefined;
    expect(other?.kind === 'if' && kinds(other.otherwise)).toEqual(['assign']);
  });

  it('reads classes, functions and imports', () => {
    const source = [
      'from torch import nn, optim as o',
      'import torch.nn.functional as F, numpy',
      '@dataclass(frozen=True)',
      'class Net(nn.Module, metaclass=M):',
      '    """Text: with # signs."""',
      '    def forward(self, x: torch.Tensor, *args, mask=None, **kw) -> torch.Tensor:',
      '        return x',
    ].join('\n');
    const [first, second, net] = parsePython(source);
    expect(first).toEqual({
      kind: 'import',
      names: [
        { name: 'nn', path: 'torch.nn' },
        { name: 'o', path: 'torch.optim' },
      ],
    });
    expect(second).toEqual({
      kind: 'import',
      names: [
        { name: 'F', path: 'torch.nn.functional' },
        { name: 'numpy', path: 'numpy' },
      ],
    });
    expect(net).toMatchObject({ kind: 'class', name: 'Net', bases: [{ name: 'Module' }] });
    const forward = net?.kind === 'class' ? net.body[1] : undefined;
    expect(forward?.kind === 'function' && forward.parameters.map((entry) => entry.name)).toEqual([
      'self',
      'x',
      'args',
      'mask',
      'kw',
    ]);
  });

  it('skips what it cannot read and goes on', () => {
    expect(kinds(parsePython('x = = 1\ny = 2\n'))).toEqual(['other', 'assign']);
    expect(kinds(parsePython('match a:\n    case 1:\n        b = 1\nc = 2\n'))).toEqual([
      'other',
      'assign',
    ]);
    expect(kinds(parsePython('df.head()?\n%%time\nz = 1'))).toContain('assign');
    expect(kinds(parsePython('x = f(1, [2\nclass A:\n    pass\nb = 2'))).toEqual([
      'other',
      'class',
      'assign',
    ]);
    expect(kinds(parsePython('x = "never closed\ny = 1'))).toEqual(['assign', 'assign']);
    expect(kinds(parsePython('((((\ny = 1'))).toEqual(['other']);
    expect(parsePython('')).toEqual([]);
  });
});
