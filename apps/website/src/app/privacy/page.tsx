import type { Metadata } from 'next';
import { MoreLinks, PageHead } from '@/components/PageHead';

export const metadata: Metadata = { title: 'Privacy' };

export default function PrivacyPage() {
  return (
    <article className="wrap narrow page">
      <PageHead title="Privacy">
        This policy covers the TrainLoss desktop application (the &ldquo;App&rdquo;) and this
        website (the &ldquo;Site&rdquo;).
      </PageHead>
      <div className="prose">
        <h2>The App</h2>
        <p>
          The App does not collect usage data, analytics or crash reports. It sends no data to the
          authors of TrainLoss.
        </p>
        <p>The App connects to other services only for features that you use:</p>
        <ul>
          <li>
            <strong>Hugging Face Hub.</strong> When you search for models, datasets or papers, the
            App sends the words and filters to huggingface.co. When you look at a result, it
            downloads that repository&apos;s description, file list and card, and for a dataset the
            rows you view or search. When you open a model by its repository name, the App downloads
            its configuration and the parts of its files that the views need. It downloads whole
            models and datasets when you choose Download, when you approve a download by the agent,
            and when you first run text through a model. If you add a Hugging Face token in
            Settings, the App sends it with these requests, and to no other server.
          </li>
          <li>
            <strong>Papers.</strong> When you open a paper for the first time, or the agent reads
            it, the App downloads its PDF from arXiv, the publisher&apos;s open archive or the
            authors&apos; page.
          </li>
          <li>
            <strong>Agent providers.</strong> When you send a message to the agent, the App sends
            the conversation, the path of the open file and the output of the tools the agent ran to
            the service of the connection you chose. For a Claude or ChatGPT plan, Claude Code or
            Codex on your computer sends it under your sign-in. That service&apos;s terms and
            privacy policy apply to this data.
          </li>
          <li>
            <strong>Python Package Index.</strong> When you choose Install for a missing package,
            pip downloads the package into the Python interpreter that the App uses.
          </li>
          <li>
            <strong>Run targets.</strong> Commands in a project&apos;s targets file run in your
            terminal and connect to the computers they name.
          </li>
        </ul>
        <p>
          API keys and tokens that you add in Settings stay on your computer, encrypted by the
          operating system: with the Keychain on macOS, with DPAPI on Windows and with a system
          keyring on Linux. Where no encryption is available, the App does not store them.
        </p>

        <h2>The Site</h2>
        <p>
          The Site consists of static pages. It sets no cookies and loads no analytics or
          third-party scripts. The hosting provider may keep standard server logs, such as IP
          addresses and requested pages, under its own policy.
        </p>
      </div>
      <MoreLinks current="/privacy/" />
    </article>
  );
}
