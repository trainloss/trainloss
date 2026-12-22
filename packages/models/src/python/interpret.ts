import { parsePython, type Expression, type Parameter, type Statement } from './syntax';

/**
 * Follows Python code far enough to know which objects it makes, without running it.
 * What depends on data, files or other packages becomes `unknown`, and the code goes on.
 */

export type Value =
  /** Not known, with the call to another package it came from. */
  | { kind: 'unknown'; from?: string }
  | { kind: 'plain'; value: number | string | boolean | null }
  | ListValue
  | DictValue
  /** Something another package gives, by its full path, such as torch.nn.Linear. */
  | { kind: 'library'; path: string }
  | FunctionValue
  | ClassValue
  | ObjectValue
  | ModuleValue
  | TensorValue
  | { kind: 'super'; self: Value; after: ClassValue };

export interface ListValue {
  kind: 'list';
  items: Value[];
  /** Made by a loop of unknown length: its one item stands for all of them. */
  open?: boolean;
}

export interface DictValue {
  kind: 'dict';
  entries: Map<string | number, Value>;
}

export interface FunctionValue {
  kind: 'function';
  name: string;
  parameters: Parameter[];
  body: Statement[];
  scope: Scope;
  /** The class it is defined in, for super(). */
  owner: ClassValue | null;
  /** The object it was read from. */
  self: Value | null;
  use: 'method' | 'static' | 'class' | 'property';
}

export interface ClassValue {
  kind: 'class';
  name: string;
  bases: Value[];
  members: Map<string, Value>;
  /** Names a dataclass takes, in order. */
  fields: string[] | null;
}

/** An instance of a class in the file, such as a configuration. */
export interface ObjectValue {
  kind: 'object';
  of: ClassValue;
  fields: Map<string, Value>;
}

/** A PyTorch module, or an instance of a class in the file that is one. */
export interface ModuleValue {
  kind: 'module';
  /** The name of PyTorch's class, or of the class in the file. */
  type: string;
  of: ClassValue | null;
  /** The arguments PyTorch's class was made with, by name. */
  args: Map<string, Value>;
  /** What the module holds: everything set on self, or a container's modules. */
  fields: Map<string, Value>;
}

/** Numbers that are only known when the code runs. */
export interface TensorValue {
  kind: 'tensor';
  /** The step of the model that gives it, or null for one made from nothing. */
  step: Step | null;
  /** Its sizes, for one made with torch.zeros and the like. */
  shape: (number | null)[] | null;
  /** The module that trains it, when it is a parameter. */
  owner: ModuleValue | null;
  /** Made from sines and cosines, as fixed position encodings are. */
  wave: boolean;
}

/** One thing a model does to its data on the way from input to output. */
export interface Step {
  /** The module's type or the function's name. */
  type: string;
  /** The module that does it, or null for a function. */
  module: ModuleValue | null;
  args: Map<string, Value>;
  /** The steps it reads. */
  reads: Step[];
  /** The class in the file whose forward() it happens in. */
  inside: ModuleValue | null;
  /** The encoder a decoder attends to, or whose last state it starts from. */
  after?: Step;
}

export interface Scope {
  names: Map<string, Value>;
  parent: Scope | null;
}

export type Keywords = Map<string, Value>;

export const UNKNOWN: Value = { kind: 'unknown' };
export const NONE: Value = { kind: 'plain', value: null };

export const plain = (value: number | string | boolean | null): Value => ({ kind: 'plain', value });
export const list = (items: Value[]): ListValue => ({ kind: 'list', items });

export function numberOf(value: Value | undefined): number | null {
  if (value?.kind !== 'plain') return null;
  if (typeof value.value === 'boolean') return Number(value.value);
  return typeof value.value === 'number' ? value.value : null;
}

/** Whether Python takes a value as true, or null when that is not known. */
export function truth(value: Value): boolean | null {
  switch (value.kind) {
    case 'unknown':
    case 'library':
    case 'tensor':
      return null;
    case 'plain':
      return Boolean(value.value);
    case 'list':
      return value.items.length > 0;
    case 'dict':
      return value.entries.size > 0;
    default:
      return true;
  }
}

/** The code raises an error, or is too long to follow. */
export class Stopped extends Error {}

type Outcome = { kind: 'return'; value: Value } | { kind: 'break' } | { kind: 'continue' } | null;

const MAX_DEPTH = 60;
const MAX_ITEMS = 2_000;
const CONSTANTS: Record<string, Value> = { True: plain(true), False: plain(false), None: NONE };

export class Interpreter {
  readonly globals: Scope = {
    names: new Map([['__name__', plain('__main__')]]),
    parent: null,
  };
  /** Functions that something in the file called. */
  protected readonly called = new Set<Statement[]>();
  /** Work left, so that no file can hold up the app. */
  private budget = 300_000;
  private depth = 0;

  /** Runs a file. A statement that fails does not stop those after it. */
  file(program: Statement[]): void {
    for (const statement of program) {
      try {
        this.run([statement], this.globals);
      } catch (error) {
        if (!(error instanceof Stopped)) throw error;
      }
    }
  }

  // --- What a subclass that knows a library adds ------------------------------------------

  /** Whether a class of another package makes modules. */
  protected isModuleClass(_path: string): boolean {
    return false;
  }

  /** Calls something of another package. */
  protected callLibrary(path: string, args: Value[], keywords: Keywords): Value {
    const name = path.slice(path.lastIndexOf('.') + 1);
    const [first] = args;
    const number = numberOf(first);
    if (/^(?:math|numpy|torch)\./.test(path) && number !== null) {
      const second = numberOf(args[1]);
      if (name === 'log') {
        return plain(second === null ? Math.log(number) : Math.log(number) / Math.log(second));
      }
      if (['sqrt', 'floor', 'ceil', 'log2', 'log10', 'exp'].includes(name)) {
        return plain((Math[name as 'sqrt'] as (value: number) => number)(number));
      }
      if (name === 'pow' && second !== null) return plain(number ** second);
    }
    if (name === 'prod' && first) return this.fold(first, 1, (total, item) => total * item);
    if (path === 'collections.OrderedDict') return this.builtin('dict', args, keywords) ?? UNKNOWN;
    if (path === 'types.SimpleNamespace') {
      const of: ClassValue = {
        kind: 'class',
        name: 'SimpleNamespace',
        bases: [],
        members: new Map(),
        fields: null,
      };
      return { kind: 'object', of, fields: new Map(keywords) };
    }
    if (path === 'dataclasses.field') {
      const factory = keywords.get('default_factory');
      return keywords.get('default') ?? (factory ? this.call(factory, []) : UNKNOWN);
    }
    if (path === 'functools.partial' && first) {
      return this.partial(first, args.slice(1), keywords);
    }
    return UNKNOWN;
  }

  /** Calls a module, as in `self.conv1(x)`. */
  protected callModule(_module: ModuleValue, _args: Value[], _keywords: Keywords): Value {
    return UNKNOWN;
  }

  /** Calls a method of a tensor or a module that the file does not define. */
  protected callOther(_object: Value, _name: string, _args: Value[], _keywords: Keywords): Value {
    return UNKNOWN;
  }

  /** The result of an operator when one side is a tensor. */
  protected combine(_operator: string, _values: Value[]): Value {
    return UNKNOWN;
  }

  /** Makes a module of another package's class, or gives `module` that class's content. */
  protected makeModule(
    _type: string,
    _args: Value[],
    _keywords: Keywords,
    module: ModuleValue,
  ): ModuleValue {
    return module;
  }

  /** Runs when an instance of a class in the file is about to be made, and after. */
  protected making<T>(_of: ClassValue, make: () => T): T {
    return make();
  }

  // --- Statements ------------------------------------------------------------------------

  private spend(): void {
    this.budget -= 1;
    if (this.budget < 0) throw new Stopped('The code is too long to follow');
  }

  run(statements: Statement[], scope: Scope): Outcome {
    for (const statement of statements) {
      const outcome = this.statement(statement, scope);
      if (outcome) return outcome;
    }
    return null;
  }

  private statement(statement: Statement, scope: Scope): Outcome {
    this.spend();
    switch (statement.kind) {
      case 'assign': {
        const value = this.evaluate(statement.value, scope);
        for (const target of statement.targets) this.assign(target, value, scope);
        return null;
      }
      case 'augment': {
        const current = this.evaluate(statement.target, scope);
        const value = this.evaluate(statement.value, scope);
        // `layers += [...]` changes the list, and other names for it see that.
        if (statement.operator === '+' && current.kind === 'list') {
          current.items.push(...(this.items(value) ?? []));
          return null;
        }
        this.assign(
          statement.target,
          this.operate(statement.operator, current, value),
          scope,
        );
        return null;
      }
      case 'expression':
        this.evaluate(statement.value, scope);
        return null;
      case 'return':
        return {
          kind: 'return',
          value: statement.value ? this.evaluate(statement.value, scope) : NONE,
        };
      case 'raise':
        throw new Stopped('The code raises an error');
      case 'break':
      case 'continue':
        return { kind: statement.kind };
      case 'if':
        return this.run(this.branch(statement, scope), scope);
      case 'for': {
        const items = this.loop(this.evaluate(statement.items, scope));
        for (const item of items) {
          this.assign(statement.target, item, scope);
          const outcome = this.run(statement.body, scope);
          if (outcome?.kind === 'return') return outcome;
          if (outcome?.kind === 'break') break;
        }
        return null;
      }
      case 'while': {
        for (let turn = 0; turn < MAX_ITEMS; turn += 1) {
          const test = truth(this.evaluate(statement.test, scope));
          if (test === false || (test === null && turn > 0)) break;
          const outcome = this.run(statement.body, scope);
          if (outcome?.kind === 'return') return outcome;
          if (outcome?.kind === 'break') break;
        }
        return null;
      }
      case 'block':
        return this.run(statement.body, scope);
      case 'function':
        scope.names.set(statement.name, this.define(statement, scope, null));
        return null;
      case 'class':
        scope.names.set(statement.name, this.defineClass(statement, scope));
        return null;
      case 'import':
        for (const { name, path } of statement.names) {
          scope.names.set(name, { kind: 'library', path });
        }
        return null;
      case 'declare':
      case 'other':
        return null;
    }
  }

  /** The side of an `if` to follow. An unknown test counts as true, unless that leaves early. */
  private branch(statement: Extract<Statement, { kind: 'if' }>, scope: Scope): Statement[] {
    const test = truth(this.evaluate(statement.test, scope));
    if (test !== null) return test ? statement.body : statement.otherwise;
    const last = statement.body[statement.body.length - 1]?.kind;
    const leaves =
      last === 'raise' ||
      (!statement.otherwise.length &&
        (last === 'return' || last === 'break' || last === 'continue'));
    return leaves ? statement.otherwise : statement.body;
  }

  /** What a loop goes over. One of unknown length is followed once. */
  private loop(value: Value): Value[] {
    const items = this.items(value);
    if (items) return items.slice(0, MAX_ITEMS);
    this.guessLoop();
    return [value.kind === 'tensor' ? value : UNKNOWN];
  }

  /** Runs when a loop of unknown length is followed once. */
  protected guessLoop(): void {}

  private define(
    statement: Extract<Statement, { kind: 'function' }>,
    scope: Scope,
    owner: ClassValue | null,
  ): FunctionValue {
    const marks = statement.decorators.map((mark) => (mark.kind === 'name' ? mark.name : ''));
    return {
      kind: 'function',
      name: statement.name,
      parameters: statement.parameters,
      body: statement.body,
      scope,
      owner,
      self: null,
      use: marks.includes('staticmethod')
        ? 'static'
        : marks.includes('classmethod')
          ? 'class'
          : marks.some((mark) => mark === 'property' || mark === 'cached_property')
            ? 'property'
            : 'method',
    };
  }

  private defineClass(statement: Extract<Statement, { kind: 'class' }>, scope: Scope): ClassValue {
    const bases = statement.bases.map((base) => this.evaluate(base, scope));
    const members: Scope = { names: new Map(), parent: scope };
    const made: ClassValue = {
      kind: 'class',
      name: statement.name,
      bases,
      members: members.names,
      fields: null,
    };
    for (const part of statement.body) {
      if (part.kind === 'function') members.names.set(part.name, this.define(part, scope, made));
      else this.statement(part, members);
    }
    const data =
      statement.decorators.some((mark) =>
        this.pathOf(mark.kind === 'call' ? mark.callee : mark, scope).endsWith('dataclass'),
      ) || bases.some((base) => base.kind === 'library' && base.path.endsWith('NamedTuple'));
    if (data) {
      made.fields = statement.body.flatMap((part) =>
        part.kind === 'declare'
          ? [part.name]
          : part.kind === 'assign' && part.targets[0]?.kind === 'name'
            ? [part.targets[0].name]
            : [],
      );
    }
    return made;
  }

  private pathOf(expression: Expression, scope: Scope): string {
    const value = this.evaluate(expression, scope);
    if (value.kind === 'library') return value.path;
    return expression.kind === 'name' ? expression.name : '';
  }

  assign(target: Expression, value: Value, scope: Scope): void {
    switch (target.kind) {
      case 'name':
        scope.names.set(target.name, value);
        return;
      case 'star':
        this.assign(target.value, value, scope);
        return;
      case 'list': {
        const items = this.items(value);
        const star = target.items.findIndex((item) => item.kind === 'star');
        target.items.forEach((part, index) => {
          const after = target.items.length - 1 - index;
          let taken: Value;
          // A tensor that is split keeps its history in every part.
          if (!items) taken = value.kind === 'tensor' ? value : UNKNOWN;
          else if (index === star) taken = list(items.slice(index, items.length - after));
          else {
            const at = star >= 0 && index > star ? items.length - 1 - after : index;
            const all = value.kind === 'list' && value.open ? items[0] : undefined;
            taken = items[at] ?? all ?? UNKNOWN;
          }
          this.assign(part, taken, scope);
        });
        return;
      }
      case 'attribute':
        this.setAttribute(this.evaluate(target.object, scope), target.name, value);
        return;
      case 'index': {
        const object = this.evaluate(target.object, scope);
        const at = this.evaluate(target.index, scope);
        if (object.kind === 'tensor' && value.kind === 'tensor') {
          object.wave ||= value.wave;
          object.step ??= value.step;
        }
        if (at.kind !== 'plain') return;
        if (object.kind === 'dict') object.entries.set(at.value as string | number, value);
        if (object.kind === 'list' && typeof at.value === 'number') {
          object.items[at.value < 0 ? at.value + object.items.length : at.value] = value;
        }
        if (object.kind === 'module') object.fields.set(String(at.value), value);
        return;
      }
      default:
    }
  }

  protected setAttribute(object: Value, name: string, value: Value): void {
    if (object.kind === 'module' || object.kind === 'object') object.fields.set(name, value);
    if (object.kind === 'class') object.members.set(name, value);
  }

  // --- Expressions -----------------------------------------------------------------------

  evaluate(expression: Expression, scope: Scope): Value {
    this.spend();
    switch (expression.kind) {
      case 'number':
        return plain(expression.value);
      case 'string':
        return expression.format ? this.format(expression.value, scope) : plain(expression.value);
      case 'name':
        return this.lookUp(expression.name, scope);
      case 'attribute':
        return this.attribute(this.evaluate(expression.object, scope), expression.name);
      case 'call':
        return this.evaluateCall(expression, scope);
      case 'index':
        return this.evaluateIndex(expression, scope);
      case 'list':
        return list(
          expression.items.flatMap((item) =>
            item.kind === 'star'
              ? (this.items(this.evaluate(item.value, scope)) ?? [UNKNOWN])
              : [this.evaluate(item, scope)],
          ),
        );
      case 'dict': {
        const entries: DictValue['entries'] = new Map();
        for (const entry of expression.entries) {
          const value = this.evaluate(entry.value, scope);
          const key = entry.key && this.evaluate(entry.key, scope);
          if (!key && value.kind === 'dict') value.entries.forEach((v, k) => entries.set(k, v));
          if (key?.kind === 'plain') entries.set(key.value as string | number, value);
        }
        return { kind: 'dict', entries };
      }
      case 'comprehension':
        return this.comprehension(expression, scope);
      case 'binary':
        return this.evaluateBinary(expression, scope);
      case 'unary': {
        const value = this.evaluate(expression.value, scope);
        if (expression.operator === 'not') {
          const known = truth(value);
          return known === null ? UNKNOWN : plain(!known);
        }
        if (value.kind === 'tensor') return this.combine(expression.operator, [value]);
        const number = numberOf(value);
        if (number === null || expression.operator === '~') return UNKNOWN;
        return plain(expression.operator === '-' ? -number : number);
      }
      case 'choice': {
        const test = truth(this.evaluate(expression.test, scope));
        return this.evaluate(test === false ? expression.no : expression.yes, scope);
      }
      case 'lambda':
        return {
          kind: 'function',
          name: '<lambda>',
          parameters: expression.parameters,
          body: [{ kind: 'return', value: expression.body }],
          scope,
          owner: null,
          self: null,
          use: 'static',
        };
      case 'star':
        return this.evaluate(expression.value, scope);
      case 'slice':
      case 'unknown':
        return UNKNOWN;
    }
  }

  private lookUp(name: string, scope: Scope): Value {
    for (let at: Scope | null = scope; at; at = at.parent) {
      const value = at.names.get(name);
      if (value) return value;
    }
    return CONSTANTS[name] ?? { kind: 'library', path: `builtins.${name}` };
  }

  /** An f-string, such as `f"conv{i}"`. */
  private format(text: string, scope: Scope): Value {
    let known = true;
    const out = text.replace(/\{([^{}]*)\}/g, (_, inside: string) => {
      const [statement] = parsePython(inside.replace(/[!:].*$/, ''));
      const value =
        statement?.kind === 'expression' ? this.evaluate(statement.value, scope) : UNKNOWN;
      if (value.kind !== 'plain') known = false;
      return value.kind === 'plain' ? String(value.value) : '';
    });
    return known ? plain(out) : UNKNOWN;
  }

  /** A member of a class or of what it is based on. */
  protected member(of: ClassValue, name: string): Value | null {
    const own = of.members.get(name);
    if (own) return own;
    for (const base of of.bases) {
      const found = base.kind === 'class' ? this.member(base, name) : null;
      if (found) return found;
    }
    return null;
  }

  /** A function of a class in the file, ready to be called on an object. */
  protected method(object: ObjectValue | ModuleValue, name: string): FunctionValue | null {
    const found = object.of && this.member(object.of, name);
    if (found?.kind !== 'function') return null;
    if (found.use === 'static') return found;
    return { ...found, self: found.use === 'class' ? object.of : object };
  }

  attribute(object: Value, name: string): Value {
    switch (object.kind) {
      case 'library': {
        const path = `${object.path}.${name}`;
        return /^(?:math|torch|numpy)\.pi$/.test(path) ? plain(Math.PI) : { kind: 'library', path };
      }
      case 'module':
      case 'object': {
        const own = object.fields.get(name);
        if (own) return own;
        const method = this.method(object, name);
        if (method) return method.use === 'property' ? this.call(method, []) : method;
        return (object.of && this.member(object.of, name)) ?? this.otherAttribute(object, name);
      }
      case 'class': {
        const found = this.member(object, name);
        if (found?.kind === 'function' && found.use === 'class') return { ...found, self: object };
        return found ?? (name === '__name__' ? plain(object.name) : UNKNOWN);
      }
      case 'super': {
        for (const base of object.after.bases) {
          const found = base.kind === 'class' ? this.member(base, name) : null;
          if (found?.kind === 'function') return { ...found, self: object.self };
        }
        return UNKNOWN;
      }
      default:
        return this.otherAttribute(object, name);
    }
  }

  /** An attribute that the code did not set. */
  protected otherAttribute(_object: Value, _name: string): Value {
    return UNKNOWN;
  }

  private comprehension(
    expression: Extract<Expression, { kind: 'comprehension' }>,
    scope: Scope,
  ): Value {
    const inner: Scope = { names: new Map(), parent: scope };
    const items: Value[] = [];
    const entries: DictValue['entries'] = new Map();
    let open = false;
    const clause = (at: number): void => {
      const current = expression.clauses[at];
      if (!current) {
        const value = this.evaluate(expression.value, inner);
        const key = expression.key && this.evaluate(expression.key, inner);
        if (key?.kind === 'plain') entries.set(key.value as string | number, value);
        items.push(value);
        return;
      }
      const over = this.evaluate(current.items, inner);
      open ||= !this.items(over);
      for (const item of this.loop(over)) {
        this.assign(current.target, item, inner);
        const kept = current.tests.every((test) => truth(this.evaluate(test, inner)) !== false);
        if (kept) clause(at + 1);
      }
    };
    clause(0);
    return expression.key ? { kind: 'dict', entries } : { kind: 'list', items, open };
  }

  // --- Operators -------------------------------------------------------------------------

  private evaluateBinary(
    expression: Extract<Expression, { kind: 'binary' }>,
    scope: Scope,
  ): Value {
    const { operator } = expression;
    const left = this.evaluate(expression.left, scope);
    if (operator === 'and' || operator === 'or') {
      const known = truth(left);
      if (known !== null && known === (operator === 'or')) return left;
      const right = this.evaluate(expression.right, scope);
      if (known !== null) return right;
      // Something false settles `and`, and something true settles `or`.
      return truth(right) === (operator === 'or') ? right : UNKNOWN;
    }
    return this.operate(operator, left, this.evaluate(expression.right, scope));
  }

  operate(operator: string, left: Value, right: Value): Value {
    if (operator === 'is' || operator === 'is not') {
      const same = this.same(left, right);
      return same === null ? UNKNOWN : plain(same === (operator === 'is'));
    }
    if (operator === 'in' || operator === 'not in') {
      const items = this.items(right);
      if (!items) return UNKNOWN;
      const found = items.map((item) => this.same(left, item));
      if (found.includes(true)) return plain(operator === 'in');
      return found.includes(null) ? UNKNOWN : plain(operator === 'not in');
    }
    if (left.kind === 'tensor' || right.kind === 'tensor') {
      return this.combine(operator, [left, right]);
    }
    if (operator === '==' || operator === '!=') {
      const same = this.same(left, right);
      return same === null ? UNKNOWN : plain(same === (operator === '=='));
    }
    if (operator === '+' && left.kind === 'list' && right.kind === 'list') {
      return list([...left.items, ...right.items]);
    }
    if (operator === '*' && (left.kind === 'list' || right.kind === 'list')) {
      const [items, times] = left.kind === 'list' ? [left, right] : [right as ListValue, left];
      const count = numberOf(times);
      if (count === null || count * items.items.length > MAX_ITEMS) return UNKNOWN;
      return list(Array.from({ length: Math.max(0, count) }, () => items.items).flat());
    }
    if (left.kind === 'plain' && right.kind === 'plain') {
      if (operator === '+' && typeof left.value === 'string' && typeof right.value === 'string') {
        return plain(left.value + right.value);
      }
    }
    const a = numberOf(left);
    const b = numberOf(right);
    if (a === null || b === null) return UNKNOWN;
    switch (operator) {
      case '+':
        return plain(a + b);
      case '-':
        return plain(a - b);
      case '*':
        return plain(a * b);
      case '/':
        return b ? plain(a / b) : UNKNOWN;
      case '//':
        return b ? plain(Math.floor(a / b)) : UNKNOWN;
      case '%':
        return b ? plain(a - b * Math.floor(a / b)) : UNKNOWN;
      case '**':
        return plain(a ** b);
      case '<<':
        return plain(a * 2 ** b);
      case '>>':
        return plain(Math.floor(a / 2 ** b));
      case '<':
        return plain(a < b);
      case '>':
        return plain(a > b);
      case '<=':
        return plain(a <= b);
      case '>=':
        return plain(a >= b);
      default:
        return UNKNOWN;
    }
  }

  /** Whether two values are equal, or null when that is not known. */
  private same(left: Value, right: Value): boolean | null {
    if (left.kind === 'unknown' || right.kind === 'unknown') return null;
    if (left.kind === 'plain' && right.kind === 'plain') return left.value === right.value;
    if (left.kind === 'list' && right.kind === 'list') {
      if (left.items.length !== right.items.length) return false;
      const parts = left.items.map((item, index) => this.same(item, right.items[index]!));
      return parts.includes(false) ? false : parts.includes(null) ? null : true;
    }
    if (left.kind === 'library' && right.kind === 'library') return left.path === right.path;
    // Something from a package may equal anything, except None.
    if (left.kind === 'library' || right.kind === 'library') {
      return left === NONE || right === NONE ? false : null;
    }
    // A tensor or an object is never None, a number or a word.
    return left === right;
  }

  // --- Lists and indexes -----------------------------------------------------------------

  /** The items a loop over a value goes through, or null when they are not known. */
  items(value: Value): Value[] | null {
    switch (value.kind) {
      case 'list':
        return value.items;
      case 'dict':
        return [...value.entries.keys()].map(plain);
      case 'plain':
        return typeof value.value === 'string' ? [...value.value].map(plain) : null;
      case 'module':
        return value.of ? null : [...value.fields.values()];
      default:
        return null;
    }
  }

  private evaluateIndex(
    expression: Extract<Expression, { kind: 'index' }>,
    scope: Scope,
  ): Value {
    const object = this.evaluate(expression.object, scope);
    if (object.kind === 'tensor') return this.callOther(object, '__getitem__', [], new Map());
    if (expression.index.kind === 'slice') {
      const items = this.items(object);
      if (!items) return UNKNOWN;
      const { start, stop, step } = expression.index;
      const [from, to, by] = [start, stop, step].map((part) =>
        part ? numberOf(this.evaluate(part, scope)) : undefined,
      );
      if (from === null || to === null || by === null) return UNKNOWN;
      const kept = by === -1 ? [...items].reverse() : items.slice(from, to);
      const chosen = by && by > 1 ? kept.filter((_, index) => index % by === 0) : kept;
      if (object.kind !== 'module') return list(chosen);
      const fields = new Map(chosen.map((item, index) => [String(index), item]));
      return { ...object, fields };
    }
    const at = this.evaluate(expression.index, scope);
    if (at.kind !== 'plain') return UNKNOWN;
    if (object.kind === 'dict') return object.entries.get(at.value as string | number) ?? UNKNOWN;
    if (object.kind === 'module' && typeof at.value === 'string') {
      return object.fields.get(at.value) ?? UNKNOWN;
    }
    const items = this.items(object);
    if (!items || typeof at.value !== 'number') return UNKNOWN;
    return items[at.value < 0 ? at.value + items.length : at.value] ?? UNKNOWN;
  }

  // --- Calls -----------------------------------------------------------------------------

  private evaluateCall(expression: Extract<Expression, { kind: 'call' }>, scope: Scope): Value {
    const args: Value[] = [];
    for (const arg of expression.args) {
      const value = this.evaluate(arg, scope);
      if (arg.kind !== 'star') args.push(value);
      else args.push(...(this.items(value) ?? [value]));
    }
    const keywords: Keywords = new Map();
    for (const { name, value: given } of expression.keywords) {
      const value = this.evaluate(given, scope);
      if (name) keywords.set(name, value);
      else if (value.kind === 'dict') value.entries.forEach((v, k) => keywords.set(String(k), v));
    }
    const { callee } = expression;
    if (callee.kind === 'name' && callee.name === 'super') return this.superOf(args, scope);
    if (callee.kind === 'attribute') {
      const object = this.evaluate(callee.object, scope);
      return this.callAttribute(object, callee.name, args, keywords);
    }
    return this.call(this.evaluate(callee, scope), args, keywords);
  }

  private superOf(args: Value[], scope: Scope): Value {
    const own = scope.names.get('__class__');
    const after = args[0]?.kind === 'class' ? args[0] : own;
    const self = args[1] ?? scope.names.get('__self__');
    return after?.kind === 'class' && self ? { kind: 'super', self, after } : UNKNOWN;
  }

  private callAttribute(object: Value, name: string, args: Value[], keywords: Keywords): Value {
    if (object.kind === 'super') {
      const method = this.attribute(object, name);
      if (method.kind === 'function') return this.call(method, args, keywords);
      const { self, after } = object;
      const base = this.libraryBase(after);
      // `super().__init__(...)` of a class based on nn.Sequential gives it its layers.
      if (name === '__init__' && self.kind === 'module' && base) {
        this.makeModule(base, args, keywords, self);
        return NONE;
      }
      return name === 'forward' && self.kind === 'module'
        ? this.callModule({ ...self, of: null }, args, keywords)
        : UNKNOWN;
    }
    const value = this.attribute(object, name);
    if (value.kind !== 'unknown') return this.call(value, args, keywords);
    return this.dataMethod(object, name, args) ?? this.callOther(object, name, args, keywords);
  }

  /** The class of another package that a class in the file is based on, for a module. */
  libraryBase(of: ClassValue): string | null {
    for (const base of of.bases) {
      if (base.kind === 'library' && this.isModuleClass(base.path)) return base.path;
      const found = base.kind === 'class' ? this.libraryBase(base) : null;
      if (found) return found;
    }
    return null;
  }

  call(callee: Value, args: Value[], keywords: Keywords = new Map()): Value {
    this.spend();
    switch (callee.kind) {
      case 'function':
        return this.callFunction(callee, args, keywords);
      case 'class':
        return this.instance(callee, args, keywords);
      case 'module':
        return this.callModule(callee, args, keywords);
      case 'object': {
        const method = this.method(callee, '__call__');
        return method ? this.callFunction(method, args, keywords) : UNKNOWN;
      }
      case 'library': {
        if (callee.path.startsWith('builtins.')) {
          const name = callee.path.slice('builtins.'.length);
          const value = this.builtin(name, args, keywords);
          if (value) return value;
        }
        return this.callLibrary(callee.path, args, keywords);
      }
      default:
        return this.callOther(callee, '__call__', args, keywords);
    }
  }

  private callFunction(callee: FunctionValue, args: Value[], keywords: Keywords): Value {
    if (this.depth >= MAX_DEPTH) return UNKNOWN;
    this.called.add(callee.body);
    const names = new Map<string, Value>();
    const given = callee.self ? [callee.self, ...args] : [...args];
    const left = new Map(keywords);
    if (callee.owner) names.set('__class__', callee.owner);
    if (callee.self) names.set('__self__', callee.self);
    for (const { name, rest, fallback } of callee.parameters) {
      let value: Value | undefined;
      if (rest === 'list') value = list(given.splice(0));
      else if (rest === 'dict') value = { kind: 'dict', entries: new Map(left) };
      else {
        value = given.length ? given.shift() : left.get(name);
        left.delete(name);
        value ??= fallback ? this.evaluate(fallback, callee.scope) : UNKNOWN;
      }
      names.set(name, value!);
    }
    this.depth += 1;
    try {
      const outcome = this.run(callee.body, { names, parent: callee.scope });
      return outcome?.kind === 'return' ? outcome.value : NONE;
    } finally {
      this.depth -= 1;
    }
  }

  private instance(of: ClassValue, args: Value[], keywords: Keywords): Value {
    const base = this.libraryBase(of);
    if (base) {
      return this.making(of, () => {
        const module: ModuleValue = {
          kind: 'module',
          type: of.name,
          of,
          args: new Map(),
          fields: new Map(),
        };
        const init = this.method(module, '__init__');
        if (init) this.callFunction(init, args, keywords);
        else this.makeModule(base, args, keywords, module);
        return module;
      });
    }
    const object: ObjectValue = { kind: 'object', of, fields: new Map() };
    const init = this.method(object, '__init__');
    if (init) this.callFunction(init, args, keywords);
    else {
      this.dataFields(of).forEach((name, index) => {
        const value = args[index] ?? keywords.get(name) ?? this.member(of, name) ?? UNKNOWN;
        object.fields.set(name, value);
      });
      const after = this.method(object, '__post_init__');
      if (after) this.callFunction(after, [], new Map());
    }
    return object;
  }

  private dataFields(of: ClassValue): string[] {
    const inherited = of.bases.flatMap((base) =>
      base.kind === 'class' ? this.dataFields(base) : [],
    );
    return [...new Set([...inherited, ...(of.fields ?? [])])];
  }

  private partial(callee: Value, args: Value[], keywords: Keywords): Value {
    const names = new Map<string, Value>([['callee', callee]]);
    args.forEach((value, index) => names.set(`arg${index}`, value));
    keywords.forEach((value, name) => names.set(`key_${name}`, value));
    const name = (text: string): Expression => ({ kind: 'name', name: text });
    const call: Expression = {
      kind: 'call',
      callee: name('callee'),
      args: [...args.map((_, index) => name(`arg${index}`)), { kind: 'star', value: name('rest') }],
      keywords: [
        ...[...keywords.keys()].map((key) => ({ name: key, value: name(`key_${key}`) })),
        { name: null, value: name('more') },
      ],
    };
    return {
      kind: 'function',
      name: '<partial>',
      parameters: [
        { name: 'rest', rest: 'list', type: null, fallback: null },
        { name: 'more', rest: 'dict', type: null, fallback: null },
      ],
      body: [{ kind: 'return', value: call }],
      scope: { names, parent: this.globals },
      owner: null,
      self: null,
      use: 'static',
    };
  }

  /** Methods of lists, dicts, words and containers of modules. */
  private dataMethod(object: Value, name: string, args: Value[]): Value | null {
    const [first, second] = args;
    if (object.kind === 'list') {
      if (name === 'append' && first) object.items.push(first);
      else if (name === 'extend' && first) object.items.push(...(this.items(first) ?? []));
      else if (name === 'insert' && second) {
        object.items.splice(numberOf(first) ?? object.items.length, 0, second);
      } else if (name === 'pop') {
        const at = numberOf(first) ?? -1;
        return object.items.splice(at, 1)[0] ?? UNKNOWN;
      } else if (name === 'reverse') object.items.reverse();
      else if (name === 'copy') return list([...object.items]);
      else return UNKNOWN;
      return NONE;
    }
    if (object.kind === 'dict') {
      if (name === 'items') {
        return list([...object.entries].map(([key, value]) => list([plain(key), value])));
      }
      if (name === 'values') return list([...object.entries.values()]);
      if (name === 'keys') return list([...object.entries.keys()].map(plain));
      if (name === 'get' && first?.kind === 'plain') {
        return object.entries.get(first.value as string | number) ?? second ?? NONE;
      }
      if (name === 'update' && first?.kind === 'dict') {
        first.entries.forEach((value, key) => object.entries.set(key, value));
        return NONE;
      }
      return UNKNOWN;
    }
    if (object.kind === 'plain' && typeof object.value === 'string') {
      if (name === 'lower') return plain(object.value.toLowerCase());
      if (name === 'upper') return plain(object.value.toUpperCase());
      return UNKNOWN;
    }
    return null;
  }

  private isInstance(value: Value | undefined, type: Value | undefined): Value {
    if (!value || !type || value.kind === 'unknown' || value.kind === 'tensor') return UNKNOWN;
    if (type.kind === 'list') {
      const known = type.items.map((item) => truth(this.isInstance(value, item)));
      return known.includes(true) ? plain(true) : known.includes(null) ? UNKNOWN : plain(false);
    }
    if (type.kind === 'class') {
      const own = value.kind === 'module' || value.kind === 'object' ? value.of : null;
      return plain(Boolean(own && this.descends(own, type)));
    }
    if (type.kind !== 'library') return UNKNOWN;
    const name = type.path.slice(type.path.lastIndexOf('.') + 1);
    if (value.kind === 'module') return value.type === name ? plain(true) : UNKNOWN;
    const kinds: Record<string, boolean> = {
      int: value.kind === 'plain' && Number.isInteger(value.value),
      float: value.kind === 'plain' && typeof value.value === 'number',
      bool: value.kind === 'plain' && typeof value.value === 'boolean',
      str: value.kind === 'plain' && typeof value.value === 'string',
      // Lists and tuples are one kind of value here.
      list: value.kind === 'list',
      tuple: value.kind === 'list',
      Iterable: value.kind === 'list',
      dict: value.kind === 'dict',
    };
    return name in kinds ? plain(kinds[name]!) : UNKNOWN;
  }

  private descends(of: ClassValue, from: ClassValue): boolean {
    return (
      of === from || of.bases.some((base) => base.kind === 'class' && this.descends(base, from))
    );
  }

  private fold(value: Value, start: number, join: (total: number, item: number) => number): Value {
    const numbers = this.items(value)?.map(numberOf);
    if (!numbers || numbers.includes(null)) return UNKNOWN;
    return plain((numbers as number[]).reduce((total, item) => join(total, item), start));
  }

  private builtin(name: string, args: Value[], keywords: Keywords): Value | null {
    const [first, second, third] = args;
    const number = numberOf(first);
    switch (name) {
      case 'range': {
        const values = args.map(numberOf);
        if (!values.length || values.includes(null)) return UNKNOWN;
        const [start, stop] = values.length > 1 ? [values[0]!, values[1]!] : [0, values[0]!];
        const step = values[2] ?? 1;
        const length = step ? Math.max(0, Math.ceil((stop - start) / step)) : 0;
        if (length > MAX_ITEMS) return UNKNOWN;
        return list(Array.from({ length }, (_, index) => plain(start + index * step)));
      }
      case 'len': {
        const items = first && this.items(first);
        return items && !(first.kind === 'list' && first.open) ? plain(items.length) : UNKNOWN;
      }
      case 'enumerate': {
        const from = numberOf(second ?? keywords.get('start')) ?? 0;
        const items = first && this.items(first);
        return items ? list(items.map((item, at) => list([plain(at + from), item]))) : UNKNOWN;
      }
      case 'zip': {
        const columns = args.map((arg) => this.items(arg));
        if (!columns.length || columns.includes(null)) return UNKNOWN;
        const length = Math.min(...columns.map((column) => column!.length));
        return list(
          Array.from({ length }, (_, row) => list(columns.map((column) => column![row]!))),
        );
      }
      case 'reversed':
      case 'list':
      case 'tuple':
      case 'sorted':
      case 'set': {
        const items = first ? this.items(first) : [];
        if (!items) return UNKNOWN;
        if (name === 'reversed') return list([...items].reverse());
        if (name !== 'sorted') return list([...items]);
        const numbers = items.map(numberOf);
        return numbers.includes(null)
          ? UNKNOWN
          : list((numbers as number[]).sort((a, b) => a - b).map(plain));
      }
      case 'map': {
        if (!first || !second) return UNKNOWN;
        const items = this.items(second);
        const made = (items ?? this.loop(second)).map((item) => this.call(first, [item]));
        return { kind: 'list', items: made, open: !items };
      }
      case 'dict': {
        const entries: DictValue['entries'] = new Map();
        if (first?.kind === 'dict') first.entries.forEach((value, key) => entries.set(key, value));
        else {
          for (const pair of (first && this.items(first)) ?? []) {
            const [key, value] = this.items(pair) ?? [];
            if (key?.kind === 'plain' && value) entries.set(key.value as string | number, value);
          }
        }
        keywords.forEach((value, key) => entries.set(key, value));
        return { kind: 'dict', entries };
      }
      case 'int':
        return number === null ? UNKNOWN : plain(Math.trunc(number));
      case 'float':
      case 'round':
        return number === null ? UNKNOWN : plain(name === 'round' ? Math.round(number) : number);
      case 'abs':
        return number === null ? UNKNOWN : plain(Math.abs(number));
      case 'bool': {
        const known = first ? truth(first) : false;
        return known === null ? UNKNOWN : plain(known);
      }
      case 'str':
        return first?.kind === 'plain' ? plain(String(first.value)) : UNKNOWN;
      case 'sum':
        return first ? this.fold(first, 0, (total, item) => total + item) : UNKNOWN;
      case 'max':
      case 'min':
        return this.fold(
          args.length > 1 ? list(args) : (first ?? UNKNOWN),
          name === 'max' ? -Infinity : Infinity,
          name === 'max' ? Math.max : Math.min,
        );
      case 'any':
      case 'all': {
        const known = first && this.items(first)?.map(truth);
        if (!known || known.includes(null)) return UNKNOWN;
        return plain(name === 'any' ? known.includes(true) : !known.includes(false));
      }
      case 'getattr': {
        if (!first || second?.kind !== 'plain') return UNKNOWN;
        const value = this.attribute(first, String(second.value));
        return value.kind === 'unknown' && third ? third : value;
      }
      case 'hasattr':
        if (!first || second?.kind !== 'plain') return UNKNOWN;
        if (first.kind !== 'module' && first.kind !== 'object') return UNKNOWN;
        return plain(first.fields.has(String(second.value)));
      case 'setattr':
        if (first && second?.kind === 'plain' && third) {
          this.setAttribute(first, String(second.value), third);
        }
        return NONE;
      case 'isinstance':
        return this.isInstance(first, second);
      case 'print':
        return NONE;
      default:
        return null;
    }
  }
}
