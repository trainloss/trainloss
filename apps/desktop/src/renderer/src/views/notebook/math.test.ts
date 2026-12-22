import { describe, expect, it } from 'vitest';
import { takeFormulas } from './math';

const take = (text: string) => {
  const { text: rest, formulas } = takeFormulas(text, (index) => `<${index}>`);
  return { rest, tex: formulas.map(({ tex, display }) => [tex, display]) };
};

describe('takeFormulas', () => {
  it('finds formulas in a line and on their own', () => {
    expect(take('Loss $L_i$ is\n\n$$L = -\\sum_i y_i$$\n\nfor $x_i$.')).toEqual({
      rest: 'Loss <0> is\n\n<1>\n\nfor <2>.',
      tex: [
        ['L_i', false],
        ['L = -\\sum_i y_i', true],
        ['x_i', false],
      ],
    });
  });

  it('takes a formula over several lines whole', () => {
    const lines = '$$\nx\n=\n- y\n$$';
    expect(take(lines)).toEqual({ rest: '<0>', tex: [['x\n=\n- y', true]] });
    const align = '\\begin{align*}\na &= b \\\\\n&= c\n\\end{align*}';
    expect(take(`So\n${align}\ndone`)).toEqual({ rest: 'So\n<0>\ndone', tex: [[align, true]] });
  });

  it('reads the bracket forms', () => {
    expect(take('\\\\(a_1\\\\) and \\(b\\)').tex).toEqual([
      ['a_1', false],
      ['b', false],
    ]);
    expect(take('\\\\[a\\\\]').tex).toEqual([['a', true]]);
    expect(take('text\n\\[\na + b\n\\]\ntext')).toEqual({
      rest: 'text\n<0>\ntext',
      tex: [['a + b', true]],
    });
    // Escaped brackets in running text are brackets.
    expect(take('see \\[1\\] and \\[2\\].').tex).toEqual([]);
  });

  it('leaves prices, escapes and lone signs alone', () => {
    for (const text of [
      'It costs $5 and $10.',
      'from $5-$10',
      'a \\$x\\$ b',
      'one $ sign',
      '$ pip install x\n$ python y',
      'echo $HOME and $PATH',
      'a $x\n\ny$ b',
      'https://example.com/?a=$x&b=$y',
      '[file](data/$a$.csv)',
    ]) {
      expect(take(text)).toEqual({ rest: text, tex: [] });
    }
  });

  it('leaves code alone', () => {
    for (const text of [
      'run `echo $a$` now',
      '``a ` $x$``',
      '```sh\necho $a$\n\necho $b$\n```',
      '- item\n\n    ```\n    $x$\n\n    $y$\n    ```',
      '~~~\n$x$',
    ]) {
      expect(take(text)).toEqual({ rest: text, tex: [] });
    }
    expect(take('a ` b $x$\n\nc ` d').tex).toEqual([['x', false]]);
  });

  it('keeps bars out of tables', () => {
    expect(take('| $|x|$ | b |').rest).toBe('| <0> | b |');
  });
});
