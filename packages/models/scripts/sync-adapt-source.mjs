// Copies the engine's weight carry-over (python/src/trainloss_engine/adapt.py) into
// src/codegen/adapt-source.ts, so exported notebooks start edited models from the
// checkpoint's weights the same way the app does. A test fails when the two differ.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { format, resolveConfig } from 'prettier';

const here = dirname(fileURLToPath(import.meta.url));
const source = readFileSync(
  join(here, '..', '..', '..', 'python', 'src', 'trainloss_engine', 'adapt.py'),
  'utf8',
).replace(/\r\n/g, '\n');

const out = `// Generated from python/src/trainloss_engine/adapt.py by scripts/sync-adapt-source.mjs.
// Do not edit: change adapt.py and run \`pnpm --filter @trainloss/models sync:adapt\`.

/** The engine's weight carry-over, written into notebooks for edited models. */
export const ADAPT_SOURCE = ${JSON.stringify(source)};
`;
const file = join(here, '..', 'src', 'codegen', 'adapt-source.ts');
writeFileSync(file, await format(out, { ...(await resolveConfig(file)), filepath: file }));
