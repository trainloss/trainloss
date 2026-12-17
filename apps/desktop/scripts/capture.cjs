// Captures a screenshot of the built app.
//
//   electron scripts/capture.cjs --out shot.png [--size 1440x900] [--delay 1500]
//     [--script setup.js] [--user-data-dir=<path>]
//
// --script runs a file in the renderer before the capture, which is useful for opening
// views. If the script evaluates to a value, it is printed as JSON. The app quits after
// writing the image.

const fs = require('node:fs');
const path = require('node:path');
const { app, BrowserWindow } = require('electron');

const OPTIONS = new Set(['out', 'size', 'delay', 'script']);

function readArgs(argv) {
  const args = { out: 'capture.png', size: '1440x900', delay: '1500', script: null };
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

async function capture(window) {
  if (args.script) {
    // Give the renderer time to mount before driving it.
    await wait(500);
    const code = fs.readFileSync(path.resolve(args.script), 'utf8');
    const result = await window.webContents.executeJavaScript(code, true);
    if (result !== undefined) console.log(JSON.stringify(result));
  }
  await wait(Number(args.delay));
  const image = await window.webContents.capturePage();
  fs.writeFileSync(path.resolve(args.out), image.toPNG());
}

app.on('browser-window-created', (_event, window) => {
  window.setSize(width, height);
  window.webContents.once('did-finish-load', () => {
    capture(window)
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
