# Extending TrainLoss

Each step of the workflow has a defined place where another provider can be added. Some take configuration only. Others take code in this repository.

| Step           | Built in                                                                                                                                  | Adding another                                                                                             |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Compute        | The terminal on this computer                                                                                                             | A [run target](run-targets.md) in the project, or code                                                     |
| Training logs  | JSON Lines, CSV, Hugging Face Trainer output folders                                                                                      | A log format in code                                                                                       |
| Agent model    | Claude and ChatGPT plans through Claude Code and Codex; Anthropic, OpenAI, Google Gemini and OpenAI-compatible servers through an API key | Any server that accepts the OpenAI Chat Completions API, as a connection in Settings, or a service in code |
| Agent tools    | Files, commands, model inspection, run summaries                                                                                          | A tool in code                                                                                             |
| Engine methods | `system`, `weights`, `tokenizer`, `inference`, `dataset`, `notebook`                                                                      | A Python module in code                                                                                    |

Paths below are relative to the repository root.

## Agent services

The agent runs on connections. Each connection belongs to a service in `SERVICES` in `apps/desktop/src/shared/connections.ts`, and `runTurn` in `apps/desktop/src/main/agent/runner.ts` runs a message on it in one of two ways.

A service with an API runs through TrainLoss's own tool loop. Its provider streams one model turn at a time and implements `Provider` from `apps/desktop/src/main/agent/types.ts`, whose single method, `turn`, receives the conversation and the tool definitions and returns the assistant turn, the reason it stopped and the tokens it used.

1. Add the service to `ConnectionService`, `SERVICES` and `SERVICE_ORDER` in `apps/desktop/src/shared/connections.ts`.
2. Implement `Provider` in a new file in `apps/desktop/src/main/agent/`. Store the provider's own message in the turn's `native` field. The loop sends it back unchanged on later requests, so reasoning blocks and signatures survive.
3. Create the provider in `apiProvider` in `runner.ts`. Load its SDK with a dynamic `import()` so the SDK takes no memory until the first message.

`anthropic.ts` and `openai.ts` in the same folder are complete examples. A service that is an agent of its own, such as Claude Code or Codex, runs through its program instead: `claude-code.ts` and `codex.ts` start it, answer its permission requests with the user's approvals, and report the conversation's size after each turn so auto conversations can measure it.

## Agent tools

A tool implements `Tool` from `apps/desktop/src/main/agent/types.ts`. It declares a JSON Schema for its input, and the session checks every input against that schema before the tool runs.

- Set `needsApproval` on any tool that writes files, starts programs or sends data over the network. The user then approves each call.
- Resolve paths from the model against the open folder and keep them inside it, as the file tools in `apps/desktop/src/main/agent/tools.ts` do.
- Add the tool to `TOOLS` in `tools.ts`, and its label to `TOOL_LABELS` in `apps/desktop/src/renderer/src/views/agent/items.ts`.

## Training log formats

The Runs view reads logs in the formats named by `RunFormat` in `apps/desktop/src/shared/runs.ts`.

1. Add the format to `RunFormat`, and recognize its files in `runFileFormat`.
2. Write a parser in `apps/desktop/src/main/runs/formats.ts` that returns numeric rows and the number of bytes it consumed, so that reads resume where they stopped.
3. Read the format in `readRun` in `apps/desktop/src/main/runs/index.ts`.

## Engine methods

The Python engine serves JSON-RPC methods named `namespace.name`.

1. Register each function with the `@method("namespace.name")` decorator from `trainloss_engine.rpc`.
2. Import the module in `python/src/trainloss_engine/methods.py`. When the module needs a package that may be missing, list it in `OPTIONAL_MODULES` there. Its methods then tell the app which package to install.
3. Add a new namespace to `ENGINE_NAMESPACES` in `apps/desktop/src/shared/engine.ts`. The app calls only the namespaces listed there.
