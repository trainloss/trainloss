# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through GitHub private vulnerability reporting, before disclosing them publicly. On the repository page, open the Security and quality tab and select Report a vulnerability. Do not open a public issue for a vulnerability.

A report should include:

- The TrainLoss version or commit, and the operating system.
- The steps that reproduce the problem.
- What an attacker can do with it.

## Scope

These are in scope:

- A project file, model, dataset, notebook or response from an agent provider that runs code, changes files or reads files outside the project without the user's approval.
- Access to the API keys and tokens stored in Settings, or to the sign-in folders that Claude Code and Codex keep for connections inside TrainLoss's data folder, by another user or program.
- Script in notebook output or Markdown that runs in the app's window.

These are out of scope:

- Commands and file changes that the user approved in the agent panel.
- Code that the user runs: notebooks, Python files, terminal commands and run targets.
- Vulnerabilities in Python packages that TrainLoss installs at the user's request.
