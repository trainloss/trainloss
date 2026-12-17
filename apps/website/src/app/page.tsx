import Link from 'next/link';
import type { ReactNode } from 'react';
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
        <h2 id={id ? `${id}-title` : undefined}>{title}</h2>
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
          <h1>
            TrainLoss is a desktop IDE for building and studying language models of 100 to 350
            million parameters.
          </h1>
          <div className="hero-ctas">
            <Link href="/download/" className="btn btn-big">
              Download
            </Link>
            <Link href="/docs/getting-started/" className="btn btn-big btn-ghost">
              Get started
            </Link>
          </div>
          <div className="stage">
            <Window
              src="/shots/inference.webp"
              alt="The Inference view running SmolLM2-135M on the prompt The capital of France is, with the next-token probabilities beside a 3D model of its 30 layers"
              priority
            />
          </div>
          <p className="note">
            TrainLoss is open source under the Apache License 2.0. It runs on Windows, macOS and
            Linux.
          </p>
        </div>
      </section>

      <div className="wrap features" id="features">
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
            without loading the weights. It opens model folders on your computer and repositories on
            the Hugging Face Hub.
          </p>
          <p>
            Beside the drawing, the inspector lists the parameter count by component, the attention
            layout, the activation, the normalization and the position encoding.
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
            shows the ID, the UTF-8 bytes, the merges that produced it and its row in the embedding
            matrix.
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

        <Feature
          title="Other computers, through your shell"
          media={<pre className="code-card">{TARGETS_EXAMPLE}</pre>}
        >
          <p>
            A project lists cloud machines and clusters in .trainloss/targets.json. TrainLoss runs a
            file there with the command you give it, such as ssh, and fetches the logs back to the
            Runs view.
          </p>
          <Link href="/docs/run-targets/" className="more">
            Run targets
          </Link>
        </Feature>
      </div>
    </>
  );
}
