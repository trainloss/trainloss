// Measures the memory of the built app, optionally after a script drives it.
//
//   electron scripts/measure-memory.cjs [--script steps.js] [--settle 10000]
//     [--size 1440x900] [--user-data-dir=<path>]
//
// Loads out/main like capture.cjs. Once the window has loaded, it runs --script in the
// renderer, waits --settle milliseconds and prints the memory of each Electron process
// and of each process the app started, such as the Python engine or a terminal shell.
//
// On Windows it prints the private working set, the figure in the Memory column of Task
// Manager, and the commit size. On Linux it prints the proportional set size, which splits
// each shared page among the processes that map it, and the resident set size. On macOS it
// prints the resident set size, which counts shared pages once for each process.

const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { app, BrowserWindow } = require('electron');

const OPTIONS = new Set(['script', 'settle', 'size']);

function readArgs(argv) {
  const args = { script: null, settle: '10000', size: '1440x900' };
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i].slice(2);
    if (argv[i].startsWith('--') && OPTIONS.has(key) && i + 1 < argv.length) {
      args[key] = argv[i + 1];
      i += 1;
    }
  }
  return args;
}

const args = readArgs(process.argv.slice(2));
const [width, height] = args.size.split('x').map(Number);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Memory in bytes of the Electron processes and of everything started by `root`. */
function windowsMemory(root, electronPids) {
  const script = `
    $names = @{}
    $queue = [System.Collections.Queue]::new(); $queue.Enqueue(${root})
    while ($queue.Count -gt 0) {
      $parent = $queue.Dequeue()
      foreach ($child in Get-CimInstance Win32_Process -Filter "ParentProcessId=$parent") {
        # Skip this PowerShell, which the measurement itself started.
        if ($child.ProcessId -eq $PID) { continue }
        $names[[int]$child.ProcessId] = $child.Name
        $queue.Enqueue($child.ProcessId)
      }
    }
    $ids = @(${[root, ...electronPids].join(',')}) + @($names.Keys) | Sort-Object -Unique
    $filter = ($ids | ForEach-Object { "IDProcess=$_" }) -join ' OR '
    $rows = foreach ($row in Get-CimInstance Win32_PerfFormattedData_PerfProc_Process -Filter $filter) {
      [pscustomobject]@{ pid = [int]$row.IDProcess; name = $names[[int]$row.IDProcess];
        workingSet = [int64]$row.WorkingSetPrivate; commit = [int64]$row.PrivateBytes }
    }
    ConvertTo-Json -Compress -InputObject @($rows)`;
  const output = execFileSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', script], {
    encoding: 'utf8',
  });
  return JSON.parse(output || '[]');
}

/** Proportional set size in bytes on Linux, or null where the kernel does not report it. */
function proportional(pid) {
  try {
    const match = /^Pss:\s+(\d+) kB/m.exec(fs.readFileSync(`/proc/${pid}/smaps_rollup`, 'utf8'));
    return match ? Number(match[1]) * 1024 : null;
  } catch {
    return null;
  }
}

/** Resident set sizes in bytes of the processes started by `root`, found with pgrep. */
function unixChildren(root) {
  const found = [];
  const queue = [root];
  while (queue.length > 0) {
    const parent = queue.shift();
    let children;
    try {
      children = execFileSync('pgrep', ['-P', String(parent)], { encoding: 'utf8' });
    } catch {
      continue; // pgrep exits with 1 when a process has no children.
    }
    for (const pid of children.split('\n').filter(Boolean).map(Number)) {
      const [rss, ...name] = execFileSync('ps', ['-o', 'rss=,comm=', '-p', String(pid)], {
        encoding: 'utf8',
      })
        .trim()
        .split(/\s+/);
      found.push({ pid, name: path.basename(name.join(' ')), workingSet: Number(rss) * 1024 });
      queue.push(pid);
    }
  }
  return found;
}

function table(rows, columns) {
  const mb = (bytes) => (bytes / 1024 / 1024).toFixed(1).padStart(12);
  const lines = [['Process'.padEnd(20), ...columns.map(([title]) => title.padStart(12))].join('')];
  for (const row of rows) {
    lines.push([row.name.padEnd(20), ...columns.map(([, key]) => mb(row[key]))].join(''));
  }
  return lines.join('\n');
}

function report() {
  const metrics = app.getAppMetrics();
  const types = new Map(
    metrics.map((metric) => [metric.pid, metric.type === 'Tab' ? 'Renderer' : metric.type]),
  );
  let rows;
  let columns;
  if (process.platform === 'win32') {
    rows = windowsMemory(process.pid, [...types.keys()]).map((row) => ({
      ...row,
      name: types.get(row.pid) ?? row.name ?? String(row.pid),
    }));
    columns = [
      ['Private MB', 'workingSet'],
      ['Commit MB', 'commit'],
    ];
  } else {
    // getAppMetrics reports kilobytes.
    const electron = metrics.map((metric) => ({
      pid: metric.pid,
      name: types.get(metric.pid),
      workingSet: metric.memory.workingSetSize * 1024,
    }));
    // Chromium's zygote processes on Linux run the Electron binary but are not in getAppMetrics.
    const binary = path.basename(process.execPath);
    for (const row of unixChildren(process.pid)) {
      if (types.has(row.pid)) continue;
      if (row.name === binary) types.set(row.pid, 'Zygote');
      electron.push({ ...row, name: types.get(row.pid) ?? row.name });
    }
    rows = electron;
    columns = [['Resident MB', 'workingSet']];
    if (process.platform === 'linux') {
      for (const row of rows) row.proportional = proportional(row.pid) ?? row.workingSet;
      columns.unshift(['PSS MB', 'proportional']);
    }
  }
  rows.sort((a, b) => Number(!types.has(a.pid)) - Number(!types.has(b.pid)));
  const total = (filter, name) =>
    Object.fromEntries([
      ['name', name],
      ...columns.map(([, key]) => [
        key,
        rows.filter(filter).reduce((sum, row) => sum + row[key], 0),
      ]),
    ]);
  rows.push(total((row) => types.has(row.pid), 'Electron total'));
  rows.push(total((row) => row.pid !== undefined, 'All processes'));
  console.log(table(rows, columns));
}

async function measure(window) {
  // Give the renderer time to mount before driving it.
  await wait(500);
  if (args.script) {
    const code = fs.readFileSync(path.resolve(args.script), 'utf8');
    const result = await window.webContents.executeJavaScript(code, true);
    if (result !== undefined) console.log(JSON.stringify(result));
  }
  await wait(Number(args.settle));
  report();
}

app.on('browser-window-created', (_event, window) => {
  window.setSize(width, height);
  window.webContents.once('did-finish-load', () => {
    measure(window)
      .catch((error) => {
        console.error(error);
        process.exitCode = 1;
      })
      .finally(() => {
        BrowserWindow.getAllWindows().forEach((w) => w.destroy());
        app.quit();
      });
  });
});

require(path.join(__dirname, '../out/main/index.js'));
