import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Metadata } from 'next';
import { MoreLinks, PageHead } from '@/components/PageHead';

export const metadata: Metadata = { title: 'License' };

export default async function LicensePage() {
  const text = await readFile(join(process.cwd(), '..', '..', 'LICENSE'), 'utf8');
  return (
    <div className="wrap narrow page">
      <PageHead title="License">
        TrainLoss is licensed under the Apache License, Version 2.0.
      </PageHead>
      <pre className="license">{text}</pre>
      <MoreLinks current="/license/" />
    </div>
  );
}
