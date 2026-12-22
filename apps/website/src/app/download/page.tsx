import type { Metadata } from 'next';
import Link from 'next/link';
import { IconDownload } from '@/components/Icons';
import { MoreLinks, PageHead } from '@/components/PageHead';
import { SITE } from '@/lib/site';

export const metadata: Metadata = {
  title: 'Download',
  description: 'TrainLoss runs on Windows and Linux. Install it, or build it from source.',
};

const PLATFORMS = [
  {
    name: 'Windows',
    file: 'An NSIS installer',
    detail: 'For 64-bit Windows 10 and 11.',
  },
  {
    name: 'Linux',
    file: 'An AppImage',
    detail: 'For 64-bit distributions.',
  },
];

const NEEDS = [
  {
    title: 'Python 3.10 or later',
    text: 'Notebooks and the views of Hugging Face models run in a Python engine. TrainLoss does not include Python; it uses an interpreter on your computer and installs the packages a feature needs when you choose Install.',
  },
  {
    title: 'A GPU, for training',
    text: 'The model views work without a GPU, and a pass through a Hugging Face model uses an NVIDIA GPU when PyTorch finds one. For training, use a GPU that PyTorch supports, on this computer or on a run target.',
  },
  {
    title: 'A plan or an API key, for the agent',
    text: 'The agent runs on a Claude or ChatGPT plan through Claude Code or Codex, or on an API key for Anthropic, OpenAI, Google Gemini or an OpenAI-compatible server, added under Connections in Settings. Everything else works without one.',
  },
];

/** The fingerprint of public/release-key.asc. */
const RELEASE_KEY = '0DD5 F058 8018 C127 2E65  2362 A76B 5BD4 2394 820C';

const VERIFY = `curl -fsS ${SITE.url}/release-key.asc | gpg --import
gpg --verify TrainLoss-*-linux-x86_64.AppImage.asc`;

function IconWindowFrame() {
  return (
    <svg
      viewBox="0 0 24 24"
      width="20"
      height="20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <rect x="3" y="4.5" width="18" height="15" rx="2.5" />
      <path d="M3 9h18" />
    </svg>
  );
}

export default function DownloadPage() {
  return (
    <div className="wrap page download">
      <PageHead title="Download TrainLoss">
        TrainLoss runs on Windows and Linux.{' '}
        {SITE.releases
          ? 'Installers for each release are below.'
          : 'Build an installer from the source code with two commands.'}
      </PageHead>

      <ul className="platforms">
        {PLATFORMS.map((platform) => (
          <li key={platform.name} className="card platform">
            <span className="tile">
              <IconWindowFrame />
            </span>
            <h2>{platform.name}</h2>
            <p>
              {platform.file}. {platform.detail}
            </p>
            {SITE.releases ? (
              <a href={SITE.releases} className="btn">
                Download for {platform.name}
                <IconDownload />
              </a>
            ) : (
              <a href="#build" className="btn btn-soft">
                Build the installer
              </a>
            )}
          </li>
        ))}
      </ul>

      <section className="needs" aria-labelledby="needs-title">
        <h2 id="needs-title">What TrainLoss needs</h2>
        <dl className="def-list">
          {NEEDS.map((need) => (
            <div key={need.title}>
              <dt>{need.title}</dt>
              <dd>{need.text}</dd>
            </div>
          ))}
        </dl>
      </section>

      {SITE.releases ? (
        <section className="build" id="check" aria-labelledby="check-title">
          <h2 id="check-title">Check a download</h2>
          <div className="prose">
            <p>
              The Linux AppImage and the checksums of every release are signed with the{' '}
              <a href="/release-key.asc">TrainLoss release key</a>. A good signature shows that a
              file comes from the TrainLoss maintainers. With GnuPG, import the key once, then check
              the AppImage with its <code>.asc</code> file in the same folder:
            </p>
            <pre>
              <code>{VERIFY}</code>
            </pre>
            <p>
              GnuPG should name “TrainLoss release signing key” and this primary key fingerprint:
            </p>
            <pre>
              <code>{RELEASE_KEY}</code>
            </pre>
            <p>
              It also warns that the key is not certified. That is expected, because you have not
              signed the key yourself.
            </p>
          </div>
        </section>
      ) : null}

      <section className="build" id="build" aria-labelledby="build-title">
        <h2 id="build-title">Build from source</h2>
        <div className="prose">
          <p>Building TrainLoss needs Node.js 22.12 or later and pnpm 10.</p>
          <p>
            {SITE.repository ? (
              <>
                Clone the <a href={SITE.repository}>repository</a>, then run these commands in its
                folder to open the app with live reloading:
              </>
            ) : (
              'In a copy of the source code, run these commands to open the app with live reloading:'
            )}
          </p>
          <pre>
            <code>{'pnpm install\npnpm dev'}</code>
          </pre>
          <p>
            <code>pnpm dist</code> builds the app and an installer for the operating system it runs
            on, in the <code>apps/desktop/release</code> folder: an NSIS installer on Windows and an
            AppImage on Linux.
          </p>
          <p>
            Next, <Link href="/docs/getting-started/">Getting started</Link> covers opening a
            project, setting up Python and looking inside a model.
          </p>
        </div>
      </section>
      <MoreLinks />
    </div>
  );
}
