import type { Metadata } from 'next';
import { SITE } from '@/lib/site';

export const metadata: Metadata = { title: 'Download' };

export default function DownloadPage() {
  return (
    <article className="wrap narrow page">
      <h1>Download</h1>
      <div className="prose">
        <p>
          TrainLoss runs on Windows, macOS and Linux. The model views, notebooks and inference need
          Python 3.10 or later, which TrainLoss does not include.
        </p>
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

        <h2>Build an installer</h2>
        <p>
          <code>pnpm dist</code> builds the app and an installer for the operating system it runs
          on, in the <code>apps/desktop/release</code> folder:
        </p>
        <ul>
          <li>Windows: an NSIS installer</li>
          <li>macOS: a disk image</li>
          <li>Linux: an AppImage and a deb package</li>
        </ul>
      </div>
    </article>
  );
}
