/** Types shared by the engine manager in the main process and the renderer. */

export interface EngineStatus {
  state: 'stopped' | 'starting' | 'running' | 'error';
  interpreter: string | null;
  pythonVersion: string | null;
  error: string | null;
}

export type EngineCallResult =
  | { ok: true; value: unknown }
  | { ok: false; code: number; message: string; missingPackages?: InstallablePackage[] };

/** Error code the engine uses when a feature needs a package that is not installed. */
export const MISSING_DEPENDENCY = -32001;

/** Error code the engine uses when it no longer holds a trace, which must run again. */
export const TRACE_GONE = -32002;

/** Engine method namespaces the renderer may call. */
export const ENGINE_NAMESPACES = [
  'system',
  'weights',
  'tokenizer',
  'inference',
  'dataset',
  'notebook',
];

export function isAllowedEngineMethod(method: string): boolean {
  const [namespace, name] = method.split('.');
  return Boolean(name) && ENGINE_NAMESPACES.includes(namespace ?? '');
}

/** Packages the app may install into the chosen interpreter when a feature needs them. */
export const INSTALLABLE_PACKAGES = [
  'numpy',
  'tokenizers',
  'pyarrow',
  'torch',
  'transformers',
  'safetensors',
  'jupyter_client',
  'ipykernel',
] as const;

export type InstallablePackage = (typeof INSTALLABLE_PACKAGES)[number];

export function isInstallablePackage(name: string): name is InstallablePackage {
  return (INSTALLABLE_PACKAGES as readonly string[]).includes(name);
}
