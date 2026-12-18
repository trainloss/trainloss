import Link from 'next/link';
import type { ReactNode } from 'react';
import {
  IconArrowRight,
  IconChevronRight,
  IconDownload,
  IconFolderPlus,
  IconLayers,
  IconLossChart,
} from '@/components/Icons';
import { Window } from '@/components/Window';

const STEPS: { icon: ReactNode; title: string; text: string }[] = [
  {
    icon: <IconFolderPlus />,
    title: 'Start a project',
    text: 'New project sets up a Llama-style pretraining run or a Hugging Face fine-tune, with the script that prepares the data.',
  },
  {
    icon: <IconLossChart />,
    title: 'Train and watch',
    text: 'Run train.py in the built-in terminal or on a cloud machine. The Runs view charts the loss as training writes it.',
  },
  {
    icon: <IconLayers />,
    title: 'Look inside',
    text: 'Open the checkpoint to see its layers in 3D, color its weights by head and run a prompt through it layer by layer.',
  },
];

const WORKS_WITH = [
  'Hugging Face Hub',
  'PyTorch',
  'Transformers',
  'safetensors',
  'Jupyter',
  'Lightning',
  'Anthropic',
  'OpenAI',
  'Gemini',
];

function Feature({
  id,
  title,
  children,
  media,
}: {
  id?: string;
  title: string;
  children: ReactNode;
  media: ReactNode;
}) {
  return (
    <section className="feature" id={id} aria-labelledby={id ? `${id}-title` : undefined}>
      <div>
        <h3 id={id ? `${id}-title` : undefined}>{title}</h3>
        {children}
      </div>
      {media}
    </section>
  );
}

export default function Home() {
  return (
    <>
      <section className="hero">
        <div className="wrap">
          <h1 className="display">
            Watch the <span className="accent">loss</span> fall.
          </h1>
          <p className="hero-lede">
            TrainLoss is a desktop IDE for building, training and studying language models of 100 to
            350 million parameters. It draws every layer in 3D, runs your notebooks and charts each
            run as it trains.
          </p>
          <div className="hero-ctas">
            <Link href="/download/" className="btn btn-big">
              Download
              <IconDownload />
            </Link>
            <Link href="/docs/getting-started/" className="btn btn-big btn-soft">
              Get started
              <IconArrowRight />
            </Link>
          </div>
        </div>
        <div className="wrap wide">
          <div className="stage">
            <div className="hand-note" aria-hidden="true">
              <svg className="hand-arrow" viewBox="0 0 120 330" fill="none">
                <path d="M112 10C66 16 26 80 24 310" />
                <path d="M10 292l14 22 14-20" />
              </svg>
              <p>
                Every layer of SmolLM2-135M,
                <br />
                drawn from its config
              </p>
            </div>
            <Window
              src="/shots/inference.webp"
              alt="The Inference view running SmolLM2-135M on the prompt The capital of France is, with the next-token probabilities beside a 3D model of its 30 layers"
              priority
            />
          </div>
          <p className="note">
            <IconChevronRight />
            TrainLoss is open source under the Apache License 2.0. It runs on Windows and Linux.
          </p>
        </div>
      </section>

      <section className="section" aria-labelledby="steps-title">
        <div className="wrap">
          <h2 className="display-2" id="steps-title">
            Build. Train. <span className="accent">Look inside.</span>
          </h2>
          <p className="section-lede">
            From an empty folder to a model you understand, in one app.
          </p>
          <ol className="steps">
            {STEPS.map((step, index) => (
              <li className="card" key={step.title}>
                <div className="card-top">
                  <span className="tile">{step.icon}</span>
                  <span className="step-label">Step {index + 1}</span>
                </div>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section className="section" id="features" aria-labelledby="features-title">
        <div className="wrap">
          <h2 className="display-2" id="features-title">
            Every part of a model, in <span className="accent">one window.</span>
          </h2>
          <p className="section-lede">
            Architecture, weights, tokens, inference, notebooks and runs, side by side.
          </p>
        </div>
        <div className="wrap features">
          <Feature
            id="architecture"
            title="Architecture in 3D"
            media={
              <Window
                src="/shots/architecture.webp"
                alt="The 30 decoder layers of SmolLM2-135M drawn as a 3D column, with the parameter count by component"
              />
            }
          >
            <p>
              TrainLoss draws a model&apos;s layers from its config.json and safetensors headers,
              without loading the weights. It opens model folders on your computer and repositories
              on the Hugging Face Hub.
            </p>
            <p>
              Beside the drawing, the inspector lists the parameter count by component, the
              attention layout, the activation, the normalization and the position encoding.
            </p>
          </Feature>

          <Feature
            title="Weights by head and unit"
            media={
              <Window
                src="/shots/weights.webp"
                alt="The Weights view coloring the attention heads and MLP units of one layer by weight norm"
              />
            }
          >
            <p>
              The Weights view colors every attention head and MLP unit by the norm of its weights.
              Pick a layer to bring it forward and compare its heads.
            </p>
          </Feature>

          <Feature
            title="Tokenization, token by token"
            media={
              <Window
                src="/shots/tokenizer.webp"
                alt="The Tokenizer view splitting a sentence into ten tokens, with the merges that built one of them"
              />
            }
          >
            <p>
              The Tokenizer view splits your text with the model&apos;s tokenizer. For each token it
              shows the ID, the UTF-8 bytes, the merges that produced it and its row in the
              embedding matrix.
            </p>
          </Feature>

          <Feature
            title="Inference, layer by layer"
            media={
              <Window
                src="/shots/attention.webp"
                alt="The Inference view with layer 10 of SmolLM2-135M brought forward, its heads colored by attention spread and the attention map of head 4"
              />
            }
          >
            <p>
              The Inference view runs a prompt through the model on your computer. It shows the
              next-token probabilities, the attention of every head and the token each layer would
              predict.
            </p>
          </Feature>

          <Feature
            title="Notebooks and scripts"
            media={
              <Window
                src="/shots/notebook.webp"
                alt="A Jupyter notebook in TrainLoss with a table and a chart in its outputs"
              />
            }
          >
            <p>
              TrainLoss opens Jupyter notebooks and runs them on a local kernel. Python files run in
              the built-in terminal, and every other file opens in the code editor.
            </p>
          </Feature>

          <Feature
            title="Training runs"
            media={
              <Window
                src="/shots/runs.webp"
                alt="Charts of training loss, learning rate and validation loss for one run"
              />
            }
          >
            <p>
              The Runs view charts metrics.jsonl files, Lightning CSV logs and Hugging Face Trainer
              folders. Charts update while training writes to them.
            </p>
            <p>
              New project offers two templates. One pretrains a Llama-style model with 134.5 million
              parameters by default. The other fine-tunes a model with the Hugging Face Trainer.
            </p>
          </Feature>

          <Feature
            title="An agent with your API key"
            media={
              <Window
                src="/shots/agent.webp"
                alt="The agent panel asking for approval before an edit, with the change shown as a diff"
              />
            }
          >
            <p>
              The agent reads and edits project files, runs commands, and summarizes models and
              training runs. It works with Anthropic, OpenAI, Google Gemini and OpenAI-compatible
              endpoints through a key you add in Settings.
            </p>
            <p>Every file change and command waits for your approval.</p>
          </Feature>
        </div>
      </section>

      <section className="section works" aria-labelledby="works-title">
        <div className="wrap">
          <h2 className="works-title" id="works-title">
            Works with the tools you already use
          </h2>
          <ul className="works-list">
            {WORKS_WITH.map((name) => (
              <li key={name}>{name}</li>
            ))}
          </ul>
        </div>
      </section>

      <section className="section" aria-label="Run targets">
        <div className="wrap">
          <div className="banner">
            <div>
              <h2>Train on a cloud GPU from the same window.</h2>
              <p>
                List a machine in .trainloss/targets.json and TrainLoss runs your file there with a
                command such as ssh, then fetches the logs back to the Runs view.
              </p>
            </div>
            <Link href="/docs/run-targets/" className="btn btn-big">
              Set up run targets
            </Link>
          </div>
        </div>
      </section>

      <section className="section cta-section" aria-labelledby="cta-title">
        <div className="wrap">
          <div className="cta">
            <h2 id="cta-title">Start your first run.</h2>
            <p>
              Download TrainLoss, open the pretraining template and train a Llama-style model with
              134.5 million parameters.
            </p>
            <div className="cta-actions">
              <Link href="/download/" className="btn btn-big btn-light">
                Download
                <IconDownload />
              </Link>
              <Link href="/docs/" className="btn btn-big btn-outline-light">
                Read the docs
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
