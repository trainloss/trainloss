import type { Metadata } from 'next';
import Link from 'next/link';
import { MoreLinks, PageHead } from '@/components/PageHead';
import { SITE } from '@/lib/site';

export const metadata: Metadata = {
  title: 'About',
  description: 'TrainLoss is the open-source workbench for your machine learning workloads.',
};

export default function AboutPage() {
  return (
    <div className="wrap narrow page">
      <PageHead title="About TrainLoss">
        TrainLoss is the workbench for your machine learning workloads.
      </PageHead>
      <div className="prose">
        <p>
          Machine learning work is usually spread across separate tools: an editor for the training
          code, notebooks for experiments, a dashboard for runs and scripts to inspect a checkpoint.
          TrainLoss puts that work in one window on your own computer, and runs training on cloud
          GPUs and clusters when a job needs more than your computer has.
        </p>

        <h2>The product</h2>
        <p>
          TrainLoss draws a model&apos;s architecture in 3D from its configuration, colors its
          weights by attention head and MLP unit, splits text with its tokenizer and runs prompts
          through it layer by layer. It opens model folders on your computer and repositories on the
          Hugging Face Hub.
        </p>
        <p>
          Around those views are the tools of a project: a code editor, Jupyter notebooks on a local
          kernel, a terminal and a Runs view that charts training logs as they are written. New
          project starts from a pretraining or a fine-tuning template. An agent that runs on your
          Claude or ChatGPT plan or your own API key can read and edit the project, with your
          approval for every change. Run targets send a file to another computer, such as a cloud
          GPU machine, through the command you give, and fetch its logs back.
        </p>
        <p>
          The <Link href="/docs/">docs</Link> describe each part.
        </p>

        <h2>How it is built</h2>
        <p>
          The app is built with Electron, React, CodeMirror, xterm.js, Three.js and PDF.js.
          Notebooks and the views of Hugging Face models run in a Python engine that TrainLoss
          starts on your computer when a feature needs it. It uses PyTorch, Transformers and the
          Hugging Face tokenizers. The engine needs Python 3.10 or later.
        </p>

        <h2>Open source</h2>
        <p>
          TrainLoss is open source under the <Link href="/license/">Apache License 2.0</Link>. It
          runs on Windows and Linux. The app collects no usage data; the{' '}
          <Link href="/privacy/">privacy policy</Link> lists the services it connects to for the
          features you use.
          {SITE.repository ? (
            <>
              {' '}
              The source code is on <a href={SITE.repository}>GitHub</a>.
            </>
          ) : null}
        </p>
      </div>
      <MoreLinks />
    </div>
  );
}
