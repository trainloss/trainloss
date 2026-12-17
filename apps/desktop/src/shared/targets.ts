/**
 * Run targets connect a project to computers other than this one: a cloud GPU machine, a
 * cluster scheduler, or any service with a command-line client. Each target is a pair of
 * command templates in the project's `.trainloss/targets.json`.
 */

export const TARGETS_FILE = '.trainloss/targets.json';

export interface RunTarget {
  name: string;
  /** Runs a Python file of the project on the target. */
  run: string;
  /** Copies results, such as training logs, from the target into the project. */
  fetch?: string;
}

export interface TargetsResult {
  targets: RunTarget[];
  /** A problem with the file, which is then ignored. */
  error: string | null;
}

const NAME_PATTERN = /^[\w .-]{1,40}$/;

/** Reads the targets file, reporting the first problem found. */
export function parseTargets(text: string): TargetsResult {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (error) {
    return { targets: [], error: `${TARGETS_FILE} is not valid JSON: ${(error as Error).message}` };
  }
  const list = (data as { targets?: unknown } | null)?.targets;
  if (!Array.isArray(list)) {
    return { targets: [], error: `${TARGETS_FILE} needs a "targets" list` };
  }
  const targets: RunTarget[] = [];
  const names = new Set<string>();
  for (const [index, entry] of list.entries()) {
    const where = `Target ${index + 1} in ${TARGETS_FILE}`;
    if (!entry || typeof entry !== 'object') {
      return { targets: [], error: `${where} is not an object` };
    }
    const { name, run, fetch } = entry as Record<string, unknown>;
    if (typeof name !== 'string' || !NAME_PATTERN.test(name)) {
      return {
        targets: [],
        error: `${where} needs a "name" of up to 40 letters, digits, spaces, dots, dashes or underscores`,
      };
    }
    if (names.has(name)) return { targets: [], error: `${TARGETS_FILE} names "${name}" twice` };
    if (typeof run !== 'string' || !run.trim()) {
      return { targets: [], error: `${where} needs a "run" command` };
    }
    if (fetch !== undefined && (typeof fetch !== 'string' || !fetch.trim())) {
      return { targets: [], error: `${where} has a "fetch" that is not a command` };
    }
    names.add(name);
    targets.push({ name, run, ...(typeof fetch === 'string' ? { fetch } : {}) });
  }
  return { targets, error: null };
}

export interface TemplateValues {
  /** The file, relative to the project folder, with forward slashes. */
  file: string;
  /** The project folder on this computer. */
  folder: string;
  /** The project folder's name. */
  name: string;
}

/**
 * Fills `{file}`, `{folder}` and `{name}` in a command template. Values go in as they are;
 * a template quotes them where its shell needs quotes.
 */
export function expandCommand(template: string, values: Partial<TemplateValues>): string {
  return template.replace(
    /\{(file|folder|name)\}/g,
    (match, key: keyof TemplateValues) => values[key] ?? match,
  );
}

/** Fields a template uses that `values` does not supply, such as `{file}` for a fetch. */
export function missingFields(template: string, values: Partial<TemplateValues>): string[] {
  const used = new Set([...template.matchAll(/\{(file|folder|name)\}/g)].map((m) => m[1]!));
  return [...used].filter((key) => values[key as keyof TemplateValues] === undefined);
}

/** Written when a project has no targets file yet. */
export const TARGETS_STARTER = `{
  "targets": [
    {
      "name": "gpu",
      "run": "ssh gpu \\"cd ~/{name} && python {file}\\"",
      "fetch": "scp -r gpu:~/{name}/runs ."
    }
  ]
}
`;
