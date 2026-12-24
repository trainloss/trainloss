# Contributing to TrainLoss

This guide covers setting up the repository, the checks a change must pass, and the conventions for commits, pull requests and product text.

Open an issue before starting a large change, so its design can be agreed first. Small fixes can go straight to a pull request.

## Set up

TrainLoss needs Node.js 22.12 or later, pnpm 10 and Python 3.10 or later. Fork the repository on GitHub, then clone your fork:

```sh
git clone https://github.com/<your-account>/trainloss.git
cd trainloss
pnpm install
pnpm dev
```

`pnpm dev` builds the app and opens it with live reloading. The app runs the engine from `python/src`, with the interpreter that [Getting started](docs/getting-started.md) describes.

To work on the engine, create a virtual environment in `python`:

```sh
cd python
python -m venv .venv
.venv/bin/pip install -e ".[dev]"   # .venv\Scripts\pip on Windows
```

## Checks

CI runs these checks on Windows, macOS and Linux. Run them before opening a pull request.

| Command                              | Folder   | Checks                                         |
| ------------------------------------ | -------- | ---------------------------------------------- |
| `pnpm lint`                          | root     | ESLint                                         |
| `pnpm format:check`                  | root     | Prettier formatting                            |
| `pnpm typecheck`                     | root     | TypeScript                                     |
| `pnpm test`                          | root     | Vitest suites of the app and packages          |
| `ruff check . ../templates`          | `python` | Python lint rules for the engine and templates |
| `ruff format --check . ../templates` | `python` | Python formatting for the engine and templates |
| `mypy`                               | `python` | Python types                                   |
| `pytest`                             | `python` | Engine and template tests                      |

The inference and template tests are skipped unless PyTorch, Transformers, safetensors and Accelerate are installed:

```sh
pip install -e ".[dev,inference]" safetensors accelerate
```

`pnpm dist` builds an installer for the current operating system. `pnpm --filter @trainloss/desktop check-package` then starts the packaged app and checks its templates, Python engine, terminal and 3D view.

## Commits

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
fix(templates): print training progress as it happens

Without a terminal, as over ssh, Python buffered the output until the
run ended.
```

- Use one of these types: `feat`, `fix`, `perf`, `refactor`, `docs`, `style`, `test`, `build`, `ci` or `chore`.
- Name the area in the scope when the change has one: `desktop`, `engine`, `viz`, `models`, `templates` or `website`.
- Write the summary in the imperative mood, in lowercase, without a final period.
- Explain in the body why the change is needed when the summary does not.
- Keep each commit to one change that builds and passes the checks.

## Pull requests

- Keep a pull request to one change.
- Add or update tests for changed behavior.
- Update the documentation in `docs` when behavior described there changes.
- Include a screenshot for a change to the interface.

## Code

- `apps/desktop` lists in `dependencies` only the packages that the main process loads at run time, which ship with the installer. Today that is `@lydell/node-pty`, for its native binaries. electron-vite bundles every other package, so add those to `devDependencies`.
- The engine imports a feature's packages when the feature is first used, and raises `MissingDependency` when they are missing. The app then offers to install them.
- Run `pnpm --filter @trainloss/desktop measure-memory` before and after a change that could affect memory use. [Memory use](docs/memory.md) describes the script.

## Product text

These rules apply to all text in the app, the website, the documentation and legal pages.

- Every sentence must be true when it ships. Do not add invented numbers, prices, testimonials, promises or "coming soon".
- Use the exact names of buttons, views and settings.
- In the app, write only labels, errors, short empty states and required text. Do not add intros, subtitles, footnotes or hints.
- Do not put example text in inputs. Put the label above the box.
- Do not add decorative bars or badges, notes in table cells or repeated names.
- Use plain sample data, not invented personas.
- In the website, the documentation and legal pages, write short factual sections with defined terms, in sentence case.
- Write one idea per sentence with active verbs. Do not use emoji, exclamation marks or scattered bold.
- Do not use these words: delve, seamless, leverage, unlock, elevate, empower, robust, cutting-edge, game-changer, effortless, streamline, harness, landscape, journey, crucial, pivotal, comprehensive, truly, simply.
- Do not use these patterns: "not just X, it's Y", "whether you're X or Y", groups of three for effect, rhetorical questions, "Moreover" or "Furthermore", colon reveals, stacked hedges or slogans.

## Releases

Maintainers release from `main`:

1. Set the new version in `apps/desktop/package.json`, `python/pyproject.toml` and `python/src/trainloss_engine/__init__.py`, describe the release in `apps/website/src/app/changelog/page.tsx`, and commit it as `chore: release 0.2.0`.
2. Tag the commit and push the tag: `git tag v0.2.0` and `git push origin v0.2.0`.
3. The Package workflow builds the Windows installer and the Linux AppImage, signs the AppImage and the checksums, and drafts a release with the installers, their checksums and the signatures. Read the drafted notes, then publish the release.

The signatures are made with the TrainLoss release key. Its public part is `apps/website/public/release-key.asc`, which the website serves, and the `RELEASE_SIGNING_KEY` repository secret holds the subkey that signs. To try the packaging and the signing without a release, run the Package workflow by hand. It then packages the app on macOS too, which a release does not include.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
