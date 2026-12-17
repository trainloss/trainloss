import type { LanguageSupport } from '@codemirror/language';
import { extension } from '../lib/paths';

export interface LanguageInfo {
  name: string;
  indent: string;
  load?: () => Promise<LanguageSupport>;
}

const PLAIN: LanguageInfo = { name: 'Plain text', indent: '  ' };

const python: LanguageInfo = {
  name: 'Python',
  indent: '    ',
  load: () => import('@codemirror/lang-python').then((m) => m.python()),
};

const typescript = (jsx: boolean): LanguageInfo => ({
  name: jsx ? 'TypeScript JSX' : 'TypeScript',
  indent: '  ',
  load: () =>
    import('@codemirror/lang-javascript').then((m) => m.javascript({ typescript: true, jsx })),
});

const javascript = (jsx: boolean): LanguageInfo => ({
  name: jsx ? 'JavaScript JSX' : 'JavaScript',
  indent: '  ',
  load: () => import('@codemirror/lang-javascript').then((m) => m.javascript({ jsx })),
});

const json: LanguageInfo = {
  name: 'JSON',
  indent: '  ',
  load: () => import('@codemirror/lang-json').then((m) => m.json()),
};

const markdown: LanguageInfo = {
  name: 'Markdown',
  indent: '  ',
  load: () => import('@codemirror/lang-markdown').then((m) => m.markdown()),
};

const yaml: LanguageInfo = {
  name: 'YAML',
  indent: '  ',
  load: () => import('@codemirror/lang-yaml').then((m) => m.yaml()),
};

const css: LanguageInfo = {
  name: 'CSS',
  indent: '  ',
  load: () => import('@codemirror/lang-css').then((m) => m.css()),
};

const html: LanguageInfo = {
  name: 'HTML',
  indent: '  ',
  load: () => import('@codemirror/lang-html').then((m) => m.html()),
};

const BY_EXTENSION: Record<string, LanguageInfo> = {
  py: python,
  pyi: python,
  ts: typescript(false),
  mts: typescript(false),
  cts: typescript(false),
  tsx: typescript(true),
  js: javascript(false),
  mjs: javascript(false),
  cjs: javascript(false),
  jsx: javascript(true),
  json: json,
  jsonl: json,
  ipynb: json,
  md: markdown,
  markdown: markdown,
  yaml: yaml,
  yml: yaml,
  css: css,
  html: html,
  htm: html,
};

export function languageFor(path: string): LanguageInfo {
  return BY_EXTENSION[extension(path)] ?? PLAIN;
}
