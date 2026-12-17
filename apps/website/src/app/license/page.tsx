import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Metadata } from 'next';

export const metadata: Metadata = { title: 'License' };

export default async function LicensePage() {
  const text = await readFile(join(process.cwd(), '..', '..', 'LICENSE'), 'utf8');
  return (
    <div className="wrap narrow page">
      <h1>License</h1>
      <p className="lede">TrainLoss is licensed under the Apache License, Version 2.0.</p>
      <pre className="license">{text}</pre>
    </div>
  );
}
