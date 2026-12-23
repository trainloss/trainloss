import type { Metadata } from 'next';
import Link from 'next/link';
import { MoreLinks, PageHead } from '@/components/PageHead';

export const metadata: Metadata = {
  title: 'Changelog',
  description: 'New features, improvements and fixes in TrainLoss, newest first.',
};

interface Release {
  version: string;
  title: string;
  intro: string;
  tags: string[];
  changes: string[];
}

const RELEASES: Release[] = [
  {
    version: '0.1.0',
    title: 'Introducing TrainLoss',
    intro:
      'TrainLoss is the workbench for machine learning workloads: training code, notebooks, training runs and views of the models they produce, in one app.',
    tags: [
      'Model views',
      'Search',
      'Notebooks',
      'Runs',
      'Templates',
      'Agent',
      'Source control',
      'Run targets',
    ],
    changes: [
      'Model views: the structure in 3D from config.json and safetensors headers, or from tensor names and shapes for other architectures; a pass that sends an input through the model step by step, drawn over the 3D view with the step it is at lit, and the calculation inside each step; weights as 3D norms, filters drawn on their maps, histograms and matrices; and the tokenizer stage by stage.',
      'Edit and export: change a model’s settings in the model panel and watch it rebuild in 3D, add, remove or skip layers and switch off units or heads, then write PyTorch or Hugging Face Transformers code and a notebook with the same changes.',
      'Search: models, datasets and papers on the Hugging Face Hub and on your computer, with filters for size, task and license. Each model says which views it has in TrainLoss, a dataset’s rows can be read and searched before it is downloaded into the project, and downloads continue where they were cut short.',
      'Papers: the paper that introduced each landmark model and the earlier work it built on.',
      'Models in your own code: a PyTorch model defined in a notebook or Python file opens in the model views under its own layer names.',
      'Landmark models from the 1958 Mark I Perceptron to OLMo 2 1B, and any model folder or Hugging Face Hub repository with a transformer config.json or safetensors weights.',
      'Projects: a code editor, a PDF viewer, Jupyter notebooks on a local kernel and a built-in terminal.',
      'Runs: charts of metrics.jsonl files, Lightning CSV logs and Hugging Face Trainer folders that update while training writes to them.',
      'Templates: pretrain a Llama-style model with 134.5 million parameters by default, or fine-tune a model with the Hugging Face Trainer.',
      'Agent: reads and edits project files and runs commands, with your approval for every change, on Claude and ChatGPT plans through Claude Code and Codex or on an API key for Anthropic, OpenAI, Google Gemini or an OpenAI-compatible server. Several accounts can be connected at once.',
      'Conversations: each project keeps its conversations with the agent, and a long one hands off to a new conversation that carries your standing instructions and where the work stands, by itself or when you choose.',
      'Source control: Git changes, diffs and history, with staging, commits, amending, undoing and folding commits that are not pushed, branches, and fetch, pull and push.',
      'Run targets: run a file on another computer through a command such as ssh and fetch its logs back to the Runs view.',
    ],
  },
];

export default function ChangelogPage() {
  return (
    <div className="wrap changelog-wrap page">
      <PageHead title="Changelog">
        New features, improvements and fixes in TrainLoss, newest first.
      </PageHead>
      <ol className="releases">
        {RELEASES.map((release) => (
          <li key={release.version} className="release">
            <p className="release-version">Version {release.version}</p>
            <div>
              <ul className="chips" aria-label="Areas">
                {release.tags.map((tag) => (
                  <li key={tag} className="chip">
                    {tag}
                  </li>
                ))}
              </ul>
              <h2>{release.title}</h2>
              <p className="release-intro">{release.intro}</p>
              <ul className="release-changes">
                {release.changes.map((change) => (
                  <li key={change}>{change}</li>
                ))}
              </ul>
            </div>
          </li>
        ))}
      </ol>
      <p className="changelog-foot">
        How to use each feature is in the <Link href="/docs/">docs</Link>.
      </p>
      <MoreLinks current="/changelog/" />
    </div>
  );
}
