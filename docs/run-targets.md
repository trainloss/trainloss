# Run targets

A run target is a computer other than this one that runs the project's Python files, such as a cloud GPU machine or a cluster login node. TrainLoss reaches a target through command-line tools installed on this computer, for example `ssh`, `scp` or a cloud provider's CLI. It stores no credentials for targets.

## The targets file

A project lists its targets in `.trainloss/targets.json`. Edit targets, at the bottom of each target menu, opens the file. If the project has no targets file, Edit targets first writes one with a starter target.

```json
{
  "targets": [
    {
      "name": "gpu",
      "run": "ssh gpu \"cd ~/{name} && python {file}\"",
      "fetch": "scp -r gpu:~/{name}/runs ."
    }
  ]
}
```

| Field   | Required | Meaning                                                                                                    |
| ------- | -------- | ---------------------------------------------------------------------------------------------------------- |
| `name`  | Yes      | The label in menus. Up to 40 letters, digits, spaces, dots, dashes or underscores, and unique in the file. |
| `run`   | Yes      | The command that runs a Python file on the target.                                                         |
| `fetch` | No       | The command that copies results from the target into the project.                                          |

When the file has an error, TrainLoss reports the first problem and ignores the file until it is fixed.

## Command templates

Before TrainLoss types a command into the terminal, it replaces these fields:

| Field      | Value                                                                                           |
| ---------- | ----------------------------------------------------------------------------------------------- |
| `{file}`   | The Python file, relative to the project folder, with forward slashes. Available in `run` only. |
| `{folder}` | The project folder on this computer.                                                            |
| `{name}`   | The name of the project folder.                                                                 |

Values are inserted unchanged. Quote them in the template where the shell needs quotes.

Commands run in the shell set under Terminal in Settings, so a template uses that shell's syntax. Windows PowerShell 5.1 has no `&&` operator outside quoted strings. In the starter target, `&&` is inside the string that `ssh` passes to the remote shell, so it works from any local shell.

## Running a file on a target

Run on target, next to Run Python file in the editor tab bar, lists the project's targets. Choosing a target saves the file and types the target's `run` command into the active terminal.

## Fetching runs

Fetch runs from a target, in the Runs view, lists the targets that have a `fetch` command. Choosing one types that command into the active terminal. Refresh in the Runs view lists runs that the fetch added. A run that is already open reloads when its files change.

## The starter target

The starter target works when:

- `~/.ssh/config` on this computer defines a host named `gpu`.
- The host has a copy of the project in a folder with the same name in its home directory.
- The training script writes its logs under `runs/` in the project.

Replace the host, paths and commands to match the target.
