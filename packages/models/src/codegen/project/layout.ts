import { PYTHON_WIDTH } from '../python-format';
import { distributionName } from './names';

/** One file of a generated project. */
export interface ProjectFile {
  /** Relative to the project's root, with forward slashes. */
  path: string;
  text?: string;
  bytes?: Uint8Array;
}

export type ProjectLayout =
  /** A project of its own: pyproject.toml, src/<package>, tests and, unless left out, a README. */
  | { kind: 'standalone' }
  /**
   * A package added to an existing Python project, whose own files stay as they are. The
   * package goes in `sourceDir`: '' for the project's root, or a folder such as 'src'.
   */
  | { kind: 'package'; sourceDir: string };

export interface ProjectCommand {
  label: string;
  command: string;
}

export interface GeneratedProject {
  files: ProjectFile[];
  /** What the code imports, as requirement specifiers. */
  dependencies: string[];
  /** The package's folder, from the project's root. */
  packageDir: string;
  /** The file to open once the project is written: its README, or the model's code without one. */
  open: string;
  commands: ProjectCommand[];
}

/** What a project holds, before it is laid out as standalone or as a package. */
export interface ProjectParts {
  title: string;
  folder: string;
  package: string;
  dependencies: string[];
  /** Console scripts: the command's suffix and the module whose main() it runs. */
  scripts: { name: string; module: string }[];
  /** Paths inside the package. */
  modules: ProjectFile[];
  /** The module that opens when the project has no README, such as model.py. */
  primary: string;
  /** File names inside tests/. */
  tests: ProjectFile[];
  /** Paths from the project's root, such as weights/ and samples/. */
  assets: ProjectFile[];
  /** A notebook from the project's root, such as notebooks/lenet5.ipynb; null leaves it out. */
  notebook: ProjectFile | null;
  /** The commands that use the project, after setting it up. */
  run: ProjectCommand[];
  /** Writes the README; null leaves it out. */
  readme: ((context: ReadmeContext) => string) | null;
}

export interface ReadmeContext {
  files: ProjectFile[];
  commands: ProjectCommand[];
  /** The package's folder, from the project's root. */
  packageDir: string;
  standalone: boolean;
  /** The notebook's path from the project's root, or null without one. */
  notebook: string | null;
}

/** What the notebook needs beyond the package's own dependencies. */
const NOTEBOOK_TOOL = 'ipykernel>=6';

export const GITIGNORE = `__pycache__/
*.py[cod]
*.egg-info/
.venv/
build/
dist/
.pytest_cache/
.ruff_cache/

# Downloaded datasets and training runs
data/
runs/
`;

function pyproject(parts: ProjectParts): string {
  const name = distributionName(parts.folder);
  const dependencies = parts.dependencies.map((item) => `    "${item}",`).join('\n');
  const scripts = parts.scripts
    .map((script) => `${name}-${script.name} = "${parts.package}.${script.module}:main"`)
    .join('\n');
  return `[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "${name}"
version = "0.1.0"
description = ${JSON.stringify(`${parts.title}, written by TrainLoss`)}
${parts.readme ? 'readme = "README.md"\n' : ''}requires-python = ">=3.10"
dependencies = [
${dependencies}
]

[project.optional-dependencies]
dev = ["pytest>=8", "ruff>=0.6"${parts.notebook ? `, "${NOTEBOOK_TOOL}"` : ''}]

[project.scripts]
${scripts}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff]
line-length = ${PYTHON_WIDTH}

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP"]
`;
}

function setupCommands(parts: ProjectParts, layout: ProjectLayout): ProjectCommand[] {
  if (layout.kind === 'package')
    return [
      {
        label: 'Install what the package needs',
        command: `pip install ${parts.dependencies.map((item) => `"${item}"`).join(' ')}`,
      },
      ...(parts.notebook
        ? [
            {
              label: 'Install the Jupyter kernel the notebook runs in',
              command: `pip install "${NOTEBOOK_TOOL}"`,
            },
          ]
        : []),
      ...(layout.sourceDir
        ? [
            {
              label: `If the project is installed with pip install -e, install it again so Python finds ${parts.package}`,
              command: 'pip install -e .',
            },
          ]
        : []),
    ];
  return [
    { label: 'Make an environment', command: 'python -m venv .venv' },
    { label: 'Turn it on (Windows)', command: '.venv\\Scripts\\activate' },
    { label: 'Turn it on (macOS and Linux)', command: 'source .venv/bin/activate' },
    { label: 'Install the project and its tools', command: 'pip install -e ".[dev]"' },
  ];
}

/** The files at their places in the project, for the layout chosen. */
export function assemble(layout: ProjectLayout, parts: ProjectParts): GeneratedProject {
  const standalone = layout.kind === 'standalone';
  const source = standalone ? 'src' : layout.sourceDir.replace(/^\/+|\/+$/g, '');
  const packageDir = source ? `${source}/${parts.package}` : parts.package;
  const moved = (path: string, file: ProjectFile): ProjectFile => ({ ...file, path });
  const tests = parts.tests.map((file) =>
    // Beside an existing project's own tests, the files carry the package's name.
    moved(
      standalone
        ? `tests/${file.path}`
        : `tests/test_${parts.package}_${file.path.replace(/^test_/, '')}`,
      file,
    ),
  );
  const body = [
    ...parts.modules.map((file) => moved(`${packageDir}/${file.path}`, file)),
    ...tests,
    ...parts.assets,
    ...(parts.notebook ? [parts.notebook] : []),
  ];
  const readmePath = standalone ? 'README.md' : `${packageDir}/README.md`;
  const top: ProjectFile[] = standalone
    ? [
        { path: 'pyproject.toml', text: pyproject(parts) },
        { path: '.gitignore', text: GITIGNORE },
      ]
    : [];
  const commands = [
    ...setupCommands(parts, layout),
    ...parts.run,
    {
      label: 'Run the tests',
      command: standalone ? 'pytest' : `pytest ${tests.map((file) => file.path).join(' ')}`,
    },
  ];
  const result = (files: ProjectFile[], open: string): GeneratedProject => ({
    files,
    dependencies: parts.dependencies,
    packageDir,
    open,
    commands,
  });
  if (!parts.readme) return result([...top, ...body], `${packageDir}/${parts.primary}`);
  const placeholder: ProjectFile = { path: readmePath, text: '' };
  const files = [...top, placeholder, ...body];
  placeholder.text = parts.readme({
    files,
    commands,
    packageDir,
    standalone,
    notebook: parts.notebook?.path ?? null,
  });
  return result(files, readmePath);
}

/** The files as an indented tree, folders first. */
export function layoutTree(files: readonly ProjectFile[]): string {
  interface Folder {
    folders: Map<string, Folder>;
    files: string[];
  }
  const root: Folder = { folders: new Map(), files: [] };
  for (const file of files) {
    const parts = file.path.split('/');
    let folder = root;
    for (const part of parts.slice(0, -1)) {
      if (!folder.folders.has(part)) folder.folders.set(part, { folders: new Map(), files: [] });
      folder = folder.folders.get(part)!;
    }
    folder.files.push(parts[parts.length - 1]!);
  }
  const lines: string[] = [];
  const walk = (folder: Folder, depth: number) => {
    const pad = '  '.repeat(depth);
    for (const [name, inner] of [...folder.folders].sort(([a], [b]) => a.localeCompare(b))) {
      lines.push(`${pad}${name}/`);
      walk(inner, depth + 1);
    }
    for (const name of folder.files.slice().sort((a, b) => a.localeCompare(b)))
      lines.push(`${pad}${name}`);
  };
  walk(root, 0);
  return lines.join('\n');
}

export function bulleted(lines: readonly string[]): string {
  return lines.map((line) => `- ${line}`).join('\n');
}

export function commandBlock(commands: readonly ProjectCommand[]): string {
  return [
    '```sh',
    ...commands
      .map((entry) => `# ${entry.label}\n${entry.command}`)
      .join('\n\n')
      .split('\n'),
    '```',
  ].join('\n');
}
