/**
 * Reads the part of Python that model code is written in. It is enough to follow
 * `__init__` and `forward` without running them. A statement it cannot read becomes
 * `other`, so one odd line never hides the rest.
 */

export type Expression =
  | { kind: 'number'; value: number }
  | { kind: 'string'; value: string; format: boolean }
  | { kind: 'name'; name: string }
  | { kind: 'attribute'; object: Expression; name: string }
  | { kind: 'call'; callee: Expression; args: Expression[]; keywords: Keyword[] }
  | { kind: 'index'; object: Expression; index: Expression }
  | {
      kind: 'slice';
      start: Expression | null;
      stop: Expression | null;
      step: Expression | null;
    }
  | { kind: 'list'; items: Expression[] }
  | { kind: 'dict'; entries: { key: Expression | null; value: Expression }[] }
  | {
      kind: 'comprehension';
      /** Set for a dict comprehension. */
      key: Expression | null;
      value: Expression;
      clauses: Clause[];
    }
  | { kind: 'binary'; operator: string; left: Expression; right: Expression }
  | { kind: 'unary'; operator: string; value: Expression }
  | { kind: 'choice'; test: Expression; yes: Expression; no: Expression }
  | { kind: 'lambda'; parameters: Parameter[]; body: Expression }
  | { kind: 'star'; value: Expression }
  | { kind: 'unknown' };

/** `name=value` in a call, or `**value` when the name is null. */
export interface Keyword {
  name: string | null;
  value: Expression;
}

export interface Clause {
  target: Expression;
  items: Expression;
  tests: Expression[];
}

export interface Parameter {
  name: string;
  /** `*args` or `**kwargs`. */
  rest: 'list' | 'dict' | null;
  type: Expression | null;
  fallback: Expression | null;
}

export type Statement =
  | { kind: 'assign'; targets: Expression[]; value: Expression }
  /** A name with a type and no value, as in a dataclass. */
  | { kind: 'declare'; name: string }
  | { kind: 'augment'; target: Expression; operator: string; value: Expression }
  | { kind: 'expression'; value: Expression }
  | { kind: 'return'; value: Expression | null }
  | { kind: 'raise' }
  | { kind: 'break' }
  | { kind: 'continue' }
  | { kind: 'if'; test: Expression; body: Statement[]; otherwise: Statement[] }
  | { kind: 'for'; target: Expression; items: Expression; body: Statement[] }
  | { kind: 'while'; test: Expression; body: Statement[] }
  /** `with` and `try`: a body that runs once. */
  | { kind: 'block'; body: Statement[] }
  | {
      kind: 'function';
      name: string;
      parameters: Parameter[];
      body: Statement[];
      decorators: Expression[];
    }
  | {
      kind: 'class';
      name: string;
      bases: Expression[];
      body: Statement[];
      decorators: Expression[];
    }
  /** Local names and the full paths they stand for. */
  | { kind: 'import'; names: { name: string; path: string }[] }
  | { kind: 'other' };

interface Token {
  kind: 'name' | 'number' | 'string' | 'sign' | 'newline' | 'indent' | 'dedent' | 'end';
  text: string;
  /** An f-string. */
  format?: boolean;
}

const NAME = /[\p{L}_][\p{L}\p{N}_]*/uy;
const NUMBER = /0[xXbBoO][\da-fA-F_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?/y;
const STRING = /([rbfuRBFU]{0,2})("""|'''|"|')/y;
const SIGN =
  /\*\*=|\/\/=|>>=|<<=|\.\.\.|->|:=|==|!=|<=|>=|\+=|-=|\*=|\/=|%=|@=|&=|\|=|\^=|\*\*|\/\/|<<|>>|[^\s]/y;

/** A line that starts a statement, which cannot happen inside brackets. */
const STATEMENT = /[ \t]*(?:class|def|from|import|return|try|while|with|raise|pass)\b/y;

function matchAt(pattern: RegExp, source: string, at: number): RegExpExecArray | null {
  pattern.lastIndex = at;
  return pattern.exec(source);
}

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  const indents = [0];
  let depth = 0;
  let at = 0;
  let lineStart = true;
  const endOfLine = (from: number) => {
    const end = source.indexOf('\n', from);
    return end === -1 ? source.length : end;
  };
  while (at < source.length) {
    if (lineStart && depth === 0) {
      let column = 0;
      while (source[at] === ' ' || source[at] === '\t') {
        column += source[at] === '\t' ? 8 - (column % 8) : 1;
        at += 1;
      }
      if (at >= source.length) break;
      if (/[\r\n#]/.test(source[at]!)) {
        at = endOfLine(at) + 1;
        continue;
      }
      lineStart = false;
      if (column > indents[indents.length - 1]!) {
        indents.push(column);
        tokens.push({ kind: 'indent', text: '' });
      }
      while (column < indents[indents.length - 1]!) {
        indents.pop();
        tokens.push({ kind: 'dedent', text: '' });
      }
    }
    const char = source[at]!;
    if (char === '\n') {
      at += 1;
      if (depth > 0 && !matchAt(STATEMENT, source, at)) continue;
      depth = 0;
      tokens.push({ kind: 'newline', text: '' });
      lineStart = true;
      continue;
    }
    if (char === '#') {
      at = endOfLine(at);
      continue;
    }
    if (char === '\\') {
      // The statement goes on in the next line.
      at = endOfLine(at) + 1;
      continue;
    }
    if (/\s/.test(char)) {
      at += 1;
      continue;
    }
    const string = matchAt(STRING, source, at);
    if (string) {
      const [opening, prefix = '', quote = '"'] = string;
      const start = at + opening.length;
      let end = start;
      while (end < source.length && !source.startsWith(quote, end)) {
        if (source[end] === '\\') end += 1;
        else if (quote.length === 1 && source[end] === '\n') break;
        end += 1;
      }
      const format = /f/i.test(prefix);
      tokens.push({ kind: 'string', text: source.slice(start, end), format });
      // A quote that is never closed ends with its line.
      at = source.startsWith(quote, end) ? end + quote.length : end;
      continue;
    }
    const number = matchAt(NUMBER, source, at);
    if (number && number[0]) {
      tokens.push({ kind: 'number', text: number[0] });
      at += number[0].length;
      continue;
    }
    const name = matchAt(NAME, source, at);
    if (name) {
      tokens.push({ kind: 'name', text: name[0] });
      at += name[0].length;
      continue;
    }
    const sign = matchAt(SIGN, source, at)![0];
    if ('([{'.includes(sign)) depth += 1;
    else if (')]}'.includes(sign)) depth = Math.max(0, depth - 1);
    tokens.push({ kind: 'sign', text: sign });
    at += sign.length;
  }
  tokens.push({ kind: 'newline', text: '' });
  for (let open = indents.length; open > 1; open -= 1) tokens.push({ kind: 'dedent', text: '' });
  tokens.push({ kind: 'end', text: '' });
  return tokens;
}

/** Thrown at a spot the reader does not understand; the statement around it is skipped. */
class Unreadable extends Error {}

const AUGMENTED = /^(?:\+|-|\*|\/|\/\/|%|\*\*|@|&|\||\^|<<|>>)=$/;
/** Binary operators, loosest first. Comparisons and `not` come before them. */
const LEVELS: readonly (readonly string[])[] = [
  ['|'],
  ['^'],
  ['&'],
  ['<<', '>>'],
  ['+', '-'],
  ['*', '/', '//', '%', '@'],
];
const COMPARISONS = new Set(['==', '!=', '<', '>', '<=', '>=', 'in', 'is']);
const CONSTANTS = new Set(['True', 'False', 'None']);
/** Words that cannot start or be a value. */
const KEYWORDS = new Set(
  'and as assert async break class continue def del elif else except finally for from global if import in is nonlocal not or pass raise return try while with yield'.split(
    ' ',
  ),
);

class Parser {
  private at = 0;

  constructor(private readonly tokens: Token[]) {}

  program(): Statement[] {
    const out: Statement[] = [];
    while (!this.on('end')) out.push(...this.statement());
    return out;
  }

  private get token(): Token {
    return this.tokens[Math.min(this.at, this.tokens.length - 1)]!;
  }

  private on(...kinds: Token['kind'][]): boolean {
    return kinds.includes(this.token.kind);
  }

  private is(text: string): boolean {
    const { kind, text: found } = this.token;
    return found === text && (kind === 'sign' || kind === 'name');
  }

  private take(text: string): boolean {
    if (!this.is(text)) return false;
    this.at += 1;
    return true;
  }

  private expect(text: string): void {
    if (!this.take(text)) throw new Unreadable(`Expected ${text}`);
  }

  private identifier(): string {
    const { kind, text } = this.token;
    if (kind !== 'name') throw new Unreadable('Expected a name');
    this.at += 1;
    return text;
  }

  // --- Statements ------------------------------------------------------------------------

  private statement(): Statement[] {
    if (this.on('dedent', 'newline')) {
      this.at += 1;
      return [];
    }
    if (this.on('indent')) return this.indented();
    const start = this.at;
    try {
      const compound = this.compound();
      return compound ? [compound] : this.line();
    } catch (error) {
      if (!(error instanceof Unreadable)) throw error;
      this.at = start;
      this.skipStatement();
      return [{ kind: 'other' }];
    }
  }

  /** Moves past a statement and the block under it. */
  private skipStatement(): void {
    while (!this.on('newline', 'end')) this.at += 1;
    if (this.on('newline')) this.at += 1;
    if (!this.on('indent')) return;
    let depth = 0;
    do {
      if (this.on('indent')) depth += 1;
      if (this.on('dedent')) depth -= 1;
      this.at += 1;
    } while (depth > 0 && !this.on('end'));
  }

  private indented(): Statement[] {
    this.at += 1;
    const body: Statement[] = [];
    while (!this.on('dedent', 'end')) {
      body.push(...this.statement());
    }
    if (this.on('dedent')) this.at += 1;
    return body;
  }

  private block(): Statement[] {
    this.expect(':');
    if (!this.on('newline')) return this.line();
    this.at += 1;
    return this.on('indent') ? this.indented() : [];
  }

  private compound(): Statement | null {
    const decorators: Expression[] = [];
    while (this.take('@')) {
      decorators.push(this.expression());
      while (this.on('newline')) this.at += 1;
    }
    this.take('async');
    if (this.take('def')) {
      const name = this.identifier();
      this.expect('(');
      const parameters = this.parameters(')');
      this.expect(')');
      if (this.take('->')) this.expression();
      return { kind: 'function', name, parameters, body: this.block(), decorators };
    }
    if (this.take('class')) {
      const name = this.identifier();
      const bases = this.take('(') ? this.args().args : [];
      return { kind: 'class', name, bases, body: this.block(), decorators };
    }
    if (this.take('if')) return this.choice();
    if (this.take('for')) {
      const target = this.targets();
      this.expect('in');
      const items = this.list();
      const body = this.block();
      const after = this.take('else') ? this.block() : [];
      const loop: Statement = { kind: 'for', target, items, body };
      return after.length ? { kind: 'block', body: [loop, ...after] } : loop;
    }
    if (this.take('while')) {
      const test = this.expression();
      const body = this.block();
      if (this.take('else')) body.push(...this.block());
      return { kind: 'while', test, body };
    }
    if (this.take('with')) {
      this.skipTo(':');
      return { kind: 'block', body: this.block() };
    }
    if (this.take('try')) {
      const body = this.block();
      while (this.is('except')) {
        this.skipTo(':');
        this.block();
      }
      if (this.take('else')) body.push(...this.block());
      if (this.take('finally')) body.push(...this.block());
      return { kind: 'block', body };
    }
    return null;
  }

  private choice(): Statement {
    const test = this.expression();
    const body = this.block();
    const otherwise = this.take('elif') ? [this.choice()] : this.take('else') ? this.block() : [];
    return { kind: 'if', test, body, otherwise };
  }

  /** Moves to `text` outside of brackets, in the same line. */
  private skipTo(text: string): void {
    let depth = 0;
    while (!this.on('newline', 'end')) {
      if (depth === 0 && this.is(text)) return;
      if (this.on('sign') && '([{'.includes(this.token.text)) depth += 1;
      if (this.on('sign') && ')]}'.includes(this.token.text)) depth -= 1;
      this.at += 1;
    }
    throw new Unreadable(`Expected ${text}`);
  }

  /** The statements in one line, which semicolons can separate. */
  private line(): Statement[] {
    const out: Statement[] = [];
    do {
      if (this.on('newline')) break;
      out.push(this.simple());
    } while (this.take(';'));
    if (this.on('end')) return out;
    if (!this.on('newline')) throw new Unreadable('Expected the end of the line');
    this.at += 1;
    return out;
  }

  private simple(): Statement {
    if (this.take('return')) {
      const empty = this.on('newline') || this.is(';');
      return { kind: 'return', value: empty ? null : this.list() };
    }
    if (this.take('import')) {
      const names: { name: string; path: string }[] = [];
      do {
        const path = this.dotted();
        const name = this.take('as') ? this.identifier() : null;
        // `import torch.nn` gives the name torch.
        names.push(
          name ? { name, path } : { name: path.split('.')[0]!, path: path.split('.')[0]! },
        );
      } while (this.take(','));
      return { kind: 'import', names };
    }
    if (this.take('from')) return this.fromImport();
    for (const kind of ['raise', 'break', 'continue'] as const) {
      if (!this.is(kind)) continue;
      this.skipLine();
      return { kind };
    }
    if (
      ['pass', 'assert', 'del', 'global', 'nonlocal'].some((w) => this.is(w))
    ) {
      this.skipLine();
      return { kind: 'other' };
    }
    const first = this.list();
    if (this.take(':')) {
      this.expression();
      if (this.take('=')) return { kind: 'assign', targets: [first], value: this.list() };
      return first.kind === 'name' ? { kind: 'declare', name: first.name } : { kind: 'other' };
    }
    if (this.on('sign') && AUGMENTED.test(this.token.text)) {
      const operator = this.token.text.slice(0, -1);
      this.at += 1;
      return { kind: 'augment', target: first, operator, value: this.list() };
    }
    if (!this.is('=')) return { kind: 'expression', value: first };
    const parts = [first];
    while (this.take('=')) parts.push(this.list());
    return { kind: 'assign', targets: parts.slice(0, -1), value: parts[parts.length - 1]! };
  }

  private skipLine(): void {
    while (!this.on('newline', 'end') && !this.is(';'))
      this.at += 1;
  }

  private dotted(): string {
    let path = this.identifier();
    while (this.take('.')) path += `.${this.identifier()}`;
    return path;
  }

  private fromImport(): Statement {
    let module = '';
    while (this.is('.') || this.is('...')) {
      module += this.token.text;
      this.at += 1;
    }
    if (!this.is('import')) module += this.dotted();
    this.expect('import');
    const names: { name: string; path: string }[] = [];
    if (this.take('*')) return { kind: 'import', names };
    const brackets = this.take('(');
    while (this.on('name')) {
      const part = this.identifier();
      const name = this.take('as') ? this.identifier() : part;
      names.push({ name, path: `${module}.${part}` });
      if (!this.take(',')) break;
    }
    if (brackets) this.expect(')');
    return { kind: 'import', names };
  }

  private parameters(end: string): Parameter[] {
    const out: Parameter[] = [];
    while (!this.is(end)) {
      if (this.take('/')) {
        // Only marks where positional parameters end.
      } else if (this.take('**')) {
        out.push({ name: this.identifier(), rest: 'dict', type: null, fallback: null });
      } else if (this.take('*')) {
        if (this.on('name')) {
          out.push({ name: this.identifier(), rest: 'list', type: null, fallback: null });
        }
      } else {
        out.push({ name: this.identifier(), rest: null, type: null, fallback: null });
      }
      if (end === ')' && this.take(':')) out[out.length - 1]!.type = this.expression();
      if (this.take('=')) out[out.length - 1]!.fallback = this.expression();
      if (!this.take(',')) break;
    }
    return out;
  }

  // --- Expressions -----------------------------------------------------------------------

  /** One expression, or several with commas between them as a list. */
  private list(): Expression {
    const first = this.starred();
    if (!this.is(',')) return first;
    const items = [first];
    while (this.take(',')) {
      const { kind } = this.token;
      if (kind === 'newline' || kind === 'end' || this.is('=') || this.is(':')) break;
      items.push(this.starred());
    }
    return { kind: 'list', items };
  }

  private starred(): Expression {
    return this.take('*') ? { kind: 'star', value: this.expression() } : this.expression();
  }

  /** What a loop assigns to: names, not a comparison that ends in `in`. */
  private targets(): Expression {
    const items: Expression[] = [];
    let several = false;
    do {
      if (this.is('in')) break;
      this.take('*');
      items.push(this.postfix());
    } while (this.take(',') && (several = true));
    return several || items.length !== 1 ? { kind: 'list', items } : items[0]!;
  }

  private expression(): Expression {
    if (this.take('lambda')) {
      const parameters = this.parameters(':');
      this.expect(':');
      return { kind: 'lambda', parameters, body: this.expression() };
    }
    if (this.take('yield') || this.take('await')) {
      this.take('from');
      if (!this.on('newline') && !this.is(')')) this.list();
      return { kind: 'unknown' };
    }
    const value = this.either();
    if (this.take(':=')) return this.expression();
    if (!this.take('if')) return value;
    const test = this.either();
    this.expect('else');
    return { kind: 'choice', test, yes: value, no: this.expression() };
  }

  private either(): Expression {
    let left = this.both();
    while (this.take('or')) left = { kind: 'binary', operator: 'or', left, right: this.both() };
    return left;
  }

  private both(): Expression {
    let left = this.inverted();
    while (this.take('and'))
      left = { kind: 'binary', operator: 'and', left, right: this.inverted() };
    return left;
  }

  private inverted(): Expression {
    return this.take('not')
      ? { kind: 'unary', operator: 'not', value: this.inverted() }
      : this.comparison();
  }

  private comparison(): Expression {
    let left = this.binary(0);
    let whole: Expression | null = null;
    for (;;) {
      let operator: string;
      if (this.is('not')) {
        this.at += 1;
        this.expect('in');
        operator = 'not in';
      } else if (COMPARISONS.has(this.token.text) && !this.on('string')) {
        operator = this.token.text;
        this.at += 1;
        if (operator === 'is' && this.take('not')) operator = 'is not';
      } else break;
      const right = this.binary(0);
      const part: Expression = { kind: 'binary', operator, left, right };
      whole = whole ? { kind: 'binary', operator: 'and', left: whole, right: part } : part;
      left = right;
    }
    return whole ?? left;
  }

  private binary(level: number): Expression {
    const operators = LEVELS[level];
    if (!operators) return this.factor();
    let left = this.binary(level + 1);
    while (this.on('sign') && operators.includes(this.token.text)) {
      const operator = this.token.text;
      this.at += 1;
      left = { kind: 'binary', operator, left, right: this.binary(level + 1) };
    }
    return left;
  }

  private factor(): Expression {
    for (const operator of ['-', '+', '~']) {
      if (this.take(operator)) return { kind: 'unary', operator, value: this.factor() };
    }
    const base = this.postfix();
    return this.take('**')
      ? { kind: 'binary', operator: '**', left: base, right: this.factor() }
      : base;
  }

  private postfix(): Expression {
    let value = this.atom();
    for (;;) {
      if (this.take('.')) value = { kind: 'attribute', object: value, name: this.identifier() };
      else if (this.take('(')) value = { kind: 'call', callee: value, ...this.args() };
      else if (this.take('[')) {
        const items = [this.subscript()];
        let several = false;
        while (this.take(',')) {
          several = true;
          if (this.is(']')) break;
          items.push(this.subscript());
        }
        this.expect(']');
        value = {
          kind: 'index',
          object: value,
          index: several ? { kind: 'list', items } : items[0]!,
        };
      } else return value;
    }
  }

  private subscript(): Expression {
    const part = () => (this.is(':') || this.is(',') || this.is(']') ? null : this.starred());
    const start = part();
    if (!this.is(':')) return start ?? { kind: 'unknown' };
    this.take(':');
    const stop = part();
    const step = this.take(':') ? part() : null;
    return { kind: 'slice', start, stop, step };
  }

  /** The arguments of a call, up to and including the closing bracket. */
  private args(): { args: Expression[]; keywords: Keyword[] } {
    const args: Expression[] = [];
    const keywords: Keyword[] = [];
    while (!this.is(')')) {
      const next = this.tokens[this.at + 1];
      if (this.take('**')) keywords.push({ name: null, value: this.expression() });
      else if (this.on('name') && next?.kind === 'sign' && next.text === '=') {
        const name = this.identifier();
        this.expect('=');
        keywords.push({ name, value: this.expression() });
      } else {
        const value = this.starred();
        const generator = this.is('for') || this.is('async');
        args.push(generator ? this.comprehension(null, value) : value);
      }
      if (!this.take(',')) break;
    }
    this.expect(')');
    return { args, keywords };
  }

  private comprehension(key: Expression | null, value: Expression): Expression {
    const clauses: Clause[] = [];
    while (this.is('for') || this.is('async')) {
      this.take('async');
      this.expect('for');
      const target = this.targets();
      this.expect('in');
      const items = this.either();
      const tests: Expression[] = [];
      while (this.take('if')) tests.push(this.either());
      clauses.push({ target, items, tests });
    }
    return { kind: 'comprehension', key, value, clauses };
  }

  private atom(): Expression {
    const { kind, text } = this.token;
    if (kind === 'number') {
      this.at += 1;
      return { kind: 'number', value: Number(text.replaceAll('_', '')) };
    }
    if (kind === 'string') {
      let value = '';
      let format = false;
      // Strings next to each other are one string.
      while (this.on('string')) {
        value += this.token.text;
        format ||= Boolean(this.token.format);
        this.at += 1;
      }
      return { kind: 'string', value, format };
    }
    if (kind === 'name' && (CONSTANTS.has(text) || !KEYWORDS.has(text))) {
      this.at += 1;
      return { kind: 'name', name: text };
    }
    if (this.take('...')) return { kind: 'unknown' };
    if (this.take('(')) return this.items(')');
    if (this.take('[')) return this.items(']');
    if (this.take('{')) return this.braces();
    throw new Unreadable(`Unexpected ${text || kind}`);
  }

  /** What stands between brackets: one value, several, or a comprehension. */
  private items(end: ')' | ']'): Expression {
    if (this.take(end)) return { kind: 'list', items: [] };
    if (this.is('yield')) {
      this.expression();
      this.expect(end);
      return { kind: 'unknown' };
    }
    const first = this.starred();
    if (this.is('for') || this.is('async')) {
      const made = this.comprehension(null, first);
      this.expect(end);
      return made;
    }
    const items = [first];
    let several = end === ']' || first.kind === 'star';
    while (this.take(',')) {
      several = true;
      if (this.is(end)) break;
      items.push(this.starred());
    }
    this.expect(end);
    return several ? { kind: 'list', items } : first;
  }

  private braces(): Expression {
    const entries: { key: Expression | null; value: Expression }[] = [];
    const items: Expression[] = [];
    while (!this.is('}')) {
      if (this.take('**')) entries.push({ key: null, value: this.expression() });
      else {
        const first = this.starred();
        if (this.take(':')) {
          const value = this.expression();
          if (this.is('for') || this.is('async')) {
            const made = this.comprehension(first, value);
            this.expect('}');
            return made;
          }
          entries.push({ key: first, value });
        } else if (this.is('for') || this.is('async')) {
          const made = this.comprehension(null, first);
          this.expect('}');
          return made;
        } else items.push(first);
      }
      if (!this.take(',')) break;
    }
    this.expect('}');
    return items.length ? { kind: 'list', items } : { kind: 'dict', entries };
  }
}

/** The statements of a Python file. */
export function parsePython(source: string): Statement[] {
  return new Parser(tokenize(source)).program();
}
