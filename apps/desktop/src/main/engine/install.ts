import { spawn } from 'node:child_process';
import { isInstallablePackage, type InstallablePackage } from '@shared/engine';
import { appendOutput } from '../output';
import { getSetting } from '../settings';
import { currentWorkspace } from '../workspace';
import { engine } from './engine';
import { findInterpreter } from './interpreter';

/**
 * Version limits pip receives with each package. tokenizers 1.0 removed the offsets and
 * pre-tokenization that tokenizer traces read; transformers 5 also needs a 0.x release.
 */
const REQUIREMENTS: Partial<Record<InstallablePackage, string>> = {
  tokenizers: 'tokenizers>=0.15,<1',
};

/**
 * Installs packages into the engine's interpreter with pip. Only names from a fixed list
 * are accepted, so the renderer cannot pass arbitrary arguments to pip.
 */
export async function installPackages(packages: string[]): Promise<boolean> {
  const invalid = packages.filter((name) => !isInstallablePackage(name));
  if (packages.length === 0 || invalid.length > 0) {
    throw new Error(`Packages that cannot be installed here: ${invalid.join(', ')}`);
  }

  const path =
    engine.interpreterPath() ??
    (
      await findInterpreter(
        await getSetting('python.interpreter'),
        currentWorkspace()?.root ?? null,
      )
    )?.path;
  if (!path) throw new Error('No Python interpreter was found');

  const requirements = packages.map((name) => REQUIREMENTS[name as InstallablePackage] ?? name);
  const args = ['-m', 'pip', 'install', '--upgrade', ...requirements];
  appendOutput(`${path} ${args.join(' ')}`);

  const code = await new Promise<number | null>((resolve) => {
    const child = spawn(path, args, { windowsHide: true, env: process.env });
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => appendOutput(chunk));
    child.stderr.on('data', (chunk: string) => appendOutput(chunk));
    child.on('error', (error) => {
      appendOutput(error.message);
      resolve(null);
    });
    child.on('exit', resolve);
  });

  const ok = code === 0;
  appendOutput(ok ? 'Installation finished' : `pip exited with code ${code ?? 'unknown'}`);
  if (ok) await engine.restart();
  return ok;
}
