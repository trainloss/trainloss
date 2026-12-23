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
    text: 'Open the checkpoint to see its structure and weights, send an input through it step by step, and change its settings to compare.',
  },
];

const COMPATIBILITY: { title: string; text: string }[] = [
  {
    title: 'Models',
    text: 'Hugging Face Hub repositories and local folders with a transformer config.json or safetensors weights. Transformer language models open in every model view; other architectures open in the Architecture view. PyTorch models defined in notebooks and Python files open in the model views too.',
  },
  {
    title: 'Datasets',
    text: 'JSON Lines, JSON, Parquet and text files, and datasets on the Hugging Face Hub, which download as Parquet.',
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
    text: 'Claude and ChatGPT plans through Claude Code and Codex, or Anthropic, OpenAI, Google Gemini and OpenAI-compatible servers with your own API key.',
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
              src="/shots/pass.webp"
              alt="The Pass view running SmolLM2-135M on the prompt The capital of France is, at layer 6: the steps down the left and, above the model in 3D, each token with its vector, how far the layer moved it and the token the model would predict"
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
              Views that take a model apart step by step, the tools to train it, and an agent that
              works inside the project.
            </p>
          </div>
        </div>
        <div className="wrap features">
          <Feature
            id="architecture"
            label="Structure"
            title="The model's structure, drawn in 3D"
            media={
              <Window
                src="/shots/architecture.webp"
                alt="The 30 decoder layers of SmolLM2-135M drawn as a 3D column, with the parameter count by component and the architecture settings in the model panel"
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
              The model panel beside the view lists the parameter count by component, the attention
              layout, the activation, the normalization and the position encoding. Change any of
              them and the model is drawn again.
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
                alt="The Weights view of SmolLM2-135M, its attention heads and MLP units colored by weight norm"
              />
            }
          >
            <p>
              The Weights view colors every attention head and MLP unit by the norm of its weights.
              Select a layer to bring it forward and compare its heads. For the landmark networks,
              each convolution&apos;s filters are drawn on its maps.
            </p>
            <p>
              Select a head or unit to see its tensors, each with a histogram of its values and a
              heat map of where they are large.
            </p>
          </Feature>

          <Feature
            label="Tokenizer"
            title="How text becomes tokens"
            media={
              <Window
                src="/shots/tokenizer.webp"
                alt="The Tokenizer view splitting The capital of France is into five tokens, drawn in 3D with a line from each token to its row of the embedding"
              />
            }
          >
            <p>
              The Tokenizer view splits text with the model&apos;s tokenizer and shows each stage:
              the words and spaces, the pieces from the vocabulary and the IDs the model reads. The
              tokens are drawn in 3D, each joined to its row of the embedding matrix; select one to
              see its ID and UTF-8 bytes.
            </p>
          </Feature>

          <Feature
            label="Pass"
            title="An input, one step at a time"
            media={
              <Window
                src="/shots/attention.webp"
                alt="Layer 6 of SmolLM2-135M in the Pass view: the calculation for France, from the layer's input to what attention and the MLP add, with the attention each token pays averaged over the nine heads"
              />
            }
          >
            <p>
              The Pass view sends an input through the model on your computer, drawn over the 3D
              view. The step it is at lights up, the camera follows it, and the text you type
              appears as tokens where the model reads them. Step through with the arrows: what each
              step does is written in the view above it, and a click on any number opens its
              calculation, one step to a line with the numbers put in.
            </p>
            <p>
              For a language model, each token shows its vector after every layer, how far the layer
              moved it and the token the model would predict if it stopped there. Its calculation
              follows it through attention, the MLP and the output, with the attention it pays to
              every token.
            </p>
          </Feature>

          <Feature
            label="Landmark networks"
            title="Classic networks, step by step"
            media={
              <Window
                src="/shots/network.webp"
                alt="LeNet-5 at layer C3 for a drawn 3: its maps written above the layer, and the calculation for one value, from the filter's largest products to its bias and activation"
              />
            }
          >
            <p>
              The landmark networks run inside TrainLoss, from the Mark I Perceptron and NETtalk to
              LeNet-5, AlexNet, VGG-16, ResNet-50, a sequence-to-sequence LSTM and the 2017
              Transformer. Each starts from an input like the one its authors used. Draw, paint or
              type your own.
            </p>
            <p>
              Each step draws its output on its layer in 3D. Click any value to see the products
              that make up its sum, the bias and the activation. The model panel lists the paper
              that introduced each model and the work it built on.
            </p>
          </Feature>

          <Feature
            label="Edit and code"
            title="Change a model, then take it to code"
            media={
              <Window
                src="/shots/edit.webp"
                alt="LeNet-5 redrawn in 3D with its first convolution changed from 6 to 10 filters, beside the layer's settings in the model panel"
              />
            }
          >
            <p>
              Change a model&apos;s settings in the model panel, add or remove layers, skip layers
              or switch off units and heads. The 3D view rebuilds as you type, and the pass runs the
              edited model.
            </p>
            <p>
              Export writes the model as PyTorch or Hugging Face Transformers code with the same
              changes, and Create notebook saves a notebook with the weights and input the app ran
              with.
            </p>
          </Feature>

          <Feature
            id="search"
            label="Search"
            title="Models, datasets and papers in one search"
            media={
              <Window
                src="/shots/search.webp"
                alt="The Search page with datasets found for tiny stories, and the rows of roneneldan/TinyStories beside them"
              />
            }
          >
            <p>
              Search looks through the Hugging Face Hub and the models, datasets and papers on your
              computer. Each model says which views it has in TrainLoss, so you know what will work
              before you download it.
            </p>
            <p>
              Read and search a dataset&apos;s rows, then download the splits you need into the
              project, where the training templates read them. A paper opens in the PDF viewer, or
              goes to the agent with your question.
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
              the built-in terminal, PDFs open in a viewer with page thumbnails, and every other
              file opens in the code editor.
            </p>
            <p>
              A PyTorch model defined in a notebook or Python file opens in the model views under
              its own layer names.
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
              training runs. It runs on a Claude or ChatGPT plan you sign in to, or on an API key
              for Anthropic, OpenAI, Google Gemini or an OpenAI-compatible server, and several
              accounts can be connected at once.
            </p>
            <p>
              Every file change and command waits for your approval. While a model is open, the
              agent sits in a tab beside it.
            </p>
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
