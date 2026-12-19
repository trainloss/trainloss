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
            <strong>Hugging Face Hub.</strong> When you open a model by its repository name, the App
            downloads the model&apos;s configuration and file headers from huggingface.co. When you
            tokenize text or run inference with that model, the Python engine downloads the model
            files. If you add a Hugging Face token in Settings, the App sends it with these
            requests.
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
