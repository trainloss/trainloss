import type { Metadata } from 'next';
import { SITE } from '@/lib/site';

export const metadata: Metadata = { title: 'Download' };

export default function DownloadPage() {
  return (
    <article className="wrap narrow page">
      <h1>Download</h1>
      <div className="prose">
        {SITE.releases ? (
          <>
            <h2>Installers</h2>
            <p>
              Installers for Windows, macOS and Linux are on the{' '}
              <a href={SITE.releases}>releases page</a>.
            </p>
          </>
        ) : null}

        <h2>Build from source</h2>
        <p>Building TrainLoss needs these programs:</p>
        <ul>
          <li>Node.js 22.12 or later</li>
          <li>pnpm 10</li>
          <li>Python 3.10 or later, for the model views, notebooks and inference</li>
        </ul>
        <p>
          {SITE.repository ? (
            <>
              Clone the <a href={SITE.repository}>repository</a>, then run these commands in its
              folder:
            </>
          ) : (
            'In a copy of the source code, run these commands:'
          )}
        </p>
        <pre>
          <code>{'pnpm install\npnpm dev'}</code>
        </pre>
        <p>
          <code>pnpm dev</code> builds the app and opens it with live reloading.
        </p>
      </div>
    </article>
  );
}
