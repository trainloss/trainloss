# Memory use

This page lists the memory TrainLoss used on Windows and Linux and describes how to repeat the measurement.

## Results on Windows

The measurements were taken on Windows 11 with a 12-thread CPU and Python 3.13.7, in a project made from the Pretrain a Llama-style model template. The model is SmolLM2-135M. Each figure is a private working set, the figure in the Memory column of Task Manager, taken 10 seconds after the step finished.

| State                  | Electron processes | Python processes | Total  |
| ---------------------- | ------------------ | ---------------- | ------ |
| Project open, no model | 82 MB              | 0 MB             | 82 MB  |
| Architecture view      | 113 MB             | 0 MB             | 113 MB |
| Tokenizer view         | 109 MB             | 43 MB            | 152 MB |
| Inference on the CPU   | 125 MB             | 356 MB           | 480 MB |
| Notebook run           | 112 MB             | 132 MB           | 244 MB |

The Python processes are the engine and, in the notebook run, the kernel. During inference the engine holds PyTorch and the model's weights. The engine exits when it has been idle for 10 minutes. Stop the engine after idle time, under Python in Settings, changes the wait.

## Results on Linux

The measurements were taken in a Debian 12 container with Python 3.11.2 and PyTorch 2.16 for the CPU, on the same project and model. The app ran on a virtual display, which draws the 3D view in software. Each figure is a proportional set size (PSS), which includes each process's share of the shared libraries it loads, so it is higher than a Windows private working set for the same work. Drawing in software also adds to the memory of the GPU process.

| State                  | Electron processes | Python processes | Total    |
| ---------------------- | ------------------ | ---------------- | -------- |
| Project open, no model | 314 MB             | 0 MB             | 314 MB   |
| Inference on the CPU   | 414 MB             | 670 MB           | 1,084 MB |

## Repeat the measurement

The script `apps/desktop/scripts/measure-memory.cjs` loads the built app, runs an optional script in its window, waits and prints the memory of each process:

```sh
pnpm --filter @trainloss/desktop build
pnpm --filter @trainloss/desktop measure-memory --settle 10000
```

| Option                   | Effect                                                                              |
| ------------------------ | ----------------------------------------------------------------------------------- |
| `--script <file>`        | Runs the JavaScript file in the app's window first, such as one that opens a model. |
| `--settle <ms>`          | Waits this long before measuring. The default is 10000.                             |
| `--size <WxH>`           | Sets the window size. The default is 1440x900.                                      |
| `--user-data-dir=<path>` | Keeps settings and state in a separate folder.                                      |

On Windows the script prints private working sets and commit sizes. On Linux it prints proportional and resident set sizes. On macOS it prints resident set sizes, which count shared pages once for each process, so their totals exceed the memory in use.
