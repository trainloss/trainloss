import Link from 'next/link';
import type { ReactNode } from 'react';
import {
  IconArrowRight,
  IconDownload,
  IconFolderPlus,
  IconLayers,
  IconLossChart,
} from '@/components/Icons';
import { Window } from '@/components/Window';

const TARGETS_EXAMPLE = `{
  "targets": [
    {
      "name": "gpu",
      "run": "ssh gpu \\"cd ~/{name} && python {file}\\"",
      "fetch": "scp -r gpu:~/{name}/runs ."
    }
  ]
}`;

const WORKFLOW: { icon: ReactNode; title: string; text: string }[] = [
  {
    icon: <IconFolderPlus />,
    title: 'Start from a template',
    text: 'New project sets up a Llama-style pretraining run or a Hugging Face fine-tune, with a script that prepares the data.',
  },
  {
    icon: <IconLossChart />,
    title: 'Train and track runs',
    text: 'Run the training script in the built-in terminal or on another machine. The Runs view charts each metric as it is written.',
  },
  {
    icon: <IconLayers />,
    title: 'Inspect the model',
    text: 'Open the checkpoint to see its architecture, compare the weights of its heads and trace a prompt through every layer.',
  },
];

const COMPATIBILITY: { title: string; text: string }[] = [
  {
    title: 'Models',
    text: 'Hugging Face Hub repositories and local folders with a transformer config.json or safetensors weights. Transformer language models can use all four model views; other architectures open in the Architecture view.',
  },
  {
    title: 'Training logs',
    text: 'metrics.jsonl files, PyTorch Lightning CSV logs and Hugging Face Trainer output folders.',
  },
  {
    title: 'Notebooks',
    text: 'Jupyter notebooks, run on a local kernel with the Python interpreter you choose.',
  },
  {
    title: 'Agent providers',
    text: 'Anthropic, OpenAI, Google Gemini and OpenAI-compatible endpoints, with your own API key.',
  },
  {
    title: 'Remote machines',
    text: 'Any computer you can reach with a command-line tool such as ssh, from cloud GPUs to cluster login nodes.',
  },
];

function Feature({
  id,
  label,
  title,
  children,
  media,
}: {
  id?: string;
  label: string;
  title: string;
  children: ReactNode;
  media: ReactNode;
}) {
  return (
    <section className="feature" id={id}>
      <div>
        <p className="eyebrow">{label}</p>
        <h3>{title}</h3>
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
          <h1>TrainLoss is the workbench for your machine learning workloads.</h1>
          <p className="hero-lede">
            Write the training code, follow every run and inspect the models it produces, from quick
            experiments on your own computer to long training runs on cloud GPUs and clusters.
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
            <Window
              src="/shots/inference.webp"
              alt="The Inference view running SmolLM2-135M on the prompt The capital of France is, with the next-token probabilities beside a 3D model of its 30 layers"
              priority
            />
          </div>
          <p className="note">
            Open source under the Apache License 2.0. Available for Windows and Linux.
          </p>
        </div>
      </section>

      <section className="section" aria-labelledby="workflow-title">
        <div className="wrap">
          <div className="section-head">
            <h2 id="workflow-title">How it works</h2>
            <p>
              One project holds the training code, the runs it produces and the resulting model.
            </p>
          </div>
          <ul className="workflow">
            {WORKFLOW.map((item) => (
              <li className="card" key={item.title}>
                <span className="tile">{item.icon}</span>
                <h3>{item.title}</h3>
                <p>{item.text}</p>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="section" id="features" aria-labelledby="features-title">
        <div className="wrap">
          <div className="section-head">
            <h2 id="features-title">Features</h2>
            <p>
              Four views of the model, the tools to train it, and an agent that works inside the
              project.
            </p>
          </div>
        </div>
        <div className="wrap features">
          <Feature
            id="architecture"
            label="Architecture"
            title="The model's structure, drawn in 3D"
            media={
              <Window
                src="/shots/architecture.webp"
                alt="The 30 decoder layers of SmolLM2-135M drawn as a 3D column, with the parameter count by component"
              />
            }
          >
            <p>
              TrainLoss draws a transformer&apos;s layers from its config.json and safetensors
              headers, without loading the weights. Convolutional, recurrent and other networks are
              drawn from the names and shapes of their tensors. It opens model folders on your
              computer and repositories on the Hugging Face Hub.
            </p>
            <p>
              The inspector lists the parameter count by component, the attention layout, the
              activation, the normalization and the position encoding.
            </p>
            <p>
              The landmark list runs from the 1958 Mark I Perceptron through LeNet-5, AlexNet,
              ResNet-50 and the 2017 Transformer to current small language models.
            </p>
          </Feature>

          <Feature
            label="Weights"
            title="Weight norms by head and unit"
            media={
              <Window
                src="/shots/weights.webp"
                alt="The Weights view coloring the attention heads and MLP units of one layer by weight norm"
              />
            }
          >
            <p>
              The Weights view colors every attention head and MLP unit by the norm of its weights.
              Select a layer to bring it forward and compare its heads.
            </p>
          </Feature>

          <Feature
            label="Tokenizer"
            title="How text becomes tokens"
            media={
              <Window
                src="/shots/tokenizer.webp"
                alt="The Tokenizer view splitting a sentence into ten tokens, with the merges that built one of them"
              />
            }
          >
            <p>
              The Tokenizer view splits text with the model&apos;s tokenizer. For each token it
              shows the ID, the UTF-8 bytes, the merges that produced it and its row in the
              embedding matrix.
            </p>
          </Feature>

          <Feature
            label="Inference"
            title="Predictions and attention, layer by layer"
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
            label="Notebooks"
            title="Notebooks, scripts and a terminal"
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
            label="Runs"
            title="Training metrics as they are written"
            media={
              <Window
                src="/shots/runs.webp"
                alt="Charts of training loss, learning rate and validation loss for one run"
              />
            }
          >
            <p>
              The Runs view charts metrics.jsonl files, Lightning CSV logs and Hugging Face Trainer
              folders, and updates while training writes to them.
            </p>
            <p>
              Two project templates are included. One pretrains a Llama-style model with 134.5
              million parameters by default. The other fine-tunes a model with the Hugging Face
              Trainer.
            </p>
          </Feature>

          <Feature
            label="Run targets"
            title="Training on other machines"
            media={<pre className="code-card">{TARGETS_EXAMPLE}</pre>}
          >
            <p>
              A project lists cloud machines and clusters in .trainloss/targets.json. TrainLoss runs
              a file there with the command you give it, such as ssh, and fetches the logs back to
              the Runs view.
            </p>
            <Link href="/docs/run-targets/" className="more">
              Run targets documentation
            </Link>
          </Feature>

          <Feature
            label="Agent"
            title="An agent that works in your project"
            media={
              <Window
                src="/shots/agent.webp"
                alt="The agent panel asking for approval before an edit, with the change shown as a diff"
              />
            }
          >
            <p>
              The agent reads and edits project files, runs commands, and summarizes models and
              training runs. It uses Anthropic, OpenAI, Google Gemini or an OpenAI-compatible
              endpoint through an API key you add in Settings.
            </p>
            <p>Every file change and command waits for your approval.</p>
          </Feature>
        </div>
      </section>

      <section className="section" aria-labelledby="compat-title">
        <div className="wrap">
          <div className="section-head">
            <h2 id="compat-title">Compatibility</h2>
            <p>TrainLoss reads the formats your models, runs and notebooks already use.</p>
          </div>
          <dl className="def-list">
            {COMPATIBILITY.map((item) => (
              <div key={item.title}>
                <dt>{item.title}</dt>
                <dd>{item.text}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section className="section" aria-labelledby="cta-title">
        <div className="wrap">
          <div className="cta">
            <div>
              <h2 id="cta-title">Download TrainLoss</h2>
              <p>Available for Windows and Linux. Open source under the Apache License 2.0.</p>
            </div>
            <div className="cta-actions">
              <Link href="/download/" className="btn btn-big btn-light">
                Download
                <IconDownload />
              </Link>
              <Link href="/docs/" className="btn btn-big btn-outline-light">
                Documentation
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
