// Starts a packaged build of TrainLoss and checks the parts that packaging can break: the
// project templates, the Python engine and the terminal. It then opens the first and last
// models under Landmarks, a network drawn from its paper and a transformer, and checks that
// both 3D views render. Without WebGL 2 the 3D checks are reported but do not fail, unless
// --require-webgl is given. Last, it runs a pass through LeNet-5, which needs the pass
// worker and the weights packed with the app.
//
//   node scripts/check-package.cjs [--app <executable>] [--require-webgl]
//     [--screenshot <file.png>]
//
// Without --app it starts what `pnpm dist` leaves in release/ for this operating system: the
// AppImage on Linux, as a user would, and the unpacked build elsewhere. The engine check
// needs Python 3.10 or later on PATH. --screenshot saves the window with the 3D view open.
// The script exits with code 1 if a check fails.

const { spawn, execFileSync } = require('node:child_process');
const fs = require('node:fs');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');

const RELEASE = path.join(__dirname, '..', 'release');
const TIMEOUT_MS = 180_000;

function readArgs(argv) {
  const args = { app: null, requireWebgl: false, screenshot: null };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--app') args.app = argv[++i];
    else if (argv[i] === '--require-webgl') args.requireWebgl = true;
    else if (argv[i] === '--screenshot') args.screenshot = argv[++i];
  }
  return args;
}

/** The newest AppImage in release/, if there is one. */
function newestAppImage() {
  if (!fs.existsSync(RELEASE)) return null;
  const images = fs.readdirSync(RELEASE).filter((name) => name.endsWith('.AppImage'));
  const age = (name) => fs.statSync(path.join(RELEASE, name)).mtimeMs;
  const newest = images.sort((a, b) => age(b) - age(a))[0];
  return newest ? path.join(RELEASE, newest) : null;
}

/** What electron-builder writes for this operating system. */
function defaultApp() {
  const appImage = process.platform === 'linux' ? newestAppImage() : null;
  if (appImage) return appImage;
  const candidates = {
    win32: [path.join(RELEASE, 'win-unpacked', 'TrainLoss.exe')],
    darwin: ['mac-arm64', 'mac', 'mac-universal'].map((folder) =>
      path.join(RELEASE, folder, 'TrainLoss.app', 'Contents', 'MacOS', 'TrainLoss'),
    ),
    linux: [path.join(RELEASE, 'linux-unpacked', 'trainloss')],
  }[process.platform];
  return (candidates ?? []).find((candidate) => fs.existsSync(candidate)) ?? null;
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolve(port));
    });
  });
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Connects to the app window over the DevTools protocol. */
async function connect(port) {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    try {
      const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = targets.find((target) => target.type === 'page');
      if (page) {
        const socket = new WebSocket(page.webSocketDebuggerUrl);
        await new Promise((resolve, reject) => {
          socket.addEventListener('open', resolve);
          socket.addEventListener('error', reject);
        });
        return socket;
      }
    } catch {
      // The app is still starting.
    }
    await wait(300);
  }
  throw new Error('The app window did not open');
}

function client(socket) {
  let next = 1;
  const pending = new Map();
  // Console errors and uncaught exceptions in the window, once Runtime.enable is sent.
  const errors = [];
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') {
      errors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(' '));
    } else if (message.method === 'Runtime.exceptionThrown') {
      const details = message.params.exceptionDetails;
      errors.push(details.exception?.description ?? details.text);
    }
    pending.get(message.id)?.(message);
    pending.delete(message.id);
  });
  const send = (method, params = {}) =>
    new Promise((resolve) => {
      const id = next++;
      pending.set(id, resolve);
      socket.send(JSON.stringify({ id, method, params }));
    });
  const evaluate = async (expression) => {
    const reply = await send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (reply.result?.exceptionDetails) {
      throw new Error(reply.result.exceptionDetails.exception?.description ?? 'Script failed');
    }
    return reply.result?.result?.value;
  };
  return { send, evaluate, errors };
}

// Runs in the app window. Each check reports whether it passed and what it found.
const CHECKS = `(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const api = window.trainloss;
  const results = [];
  const check = async (name, run) => {
    try {
      const [ok, detail] = await run();
      results.push({ name, ok, detail });
    } catch (error) {
      results.push({ name, ok: false, detail: String(error) });
    }
  };
  await check('templates', async () => {
    const names = (await api.invoke('templates:list')).map((template) => template.name);
    return [names.length > 0, names.join(', ')];
  });
  await check('engine', async () => {
    const reply = await api.invoke('engine:call', 'system.info', {});
    if (!reply.ok) return [false, JSON.stringify(reply.error ?? reply)];
    const { python, platform } = reply.value;
    return [
      true,
      'Python ' + python.version + ' at ' + python.executable + ', ' + platform.system + ' ' + platform.machine,
    ];
  });
  await check('terminal', async () => {
    let text = '';
    let last = Date.now();
    const stop = api.on('terminal:data', (payload) => {
      text += payload.data;
      last = Date.now();
    });
    const { id, shell } = await api.invoke('terminal:create', 100, 30);
    // A shell can drop keys typed before its prompt is ready, so wait for the prompt to
    // appear and the output to settle.
    const opened = Date.now();
    while (Date.now() - opened < 20000 && (!text || Date.now() - last < 800)) await wait(100);
    await api.invoke('terminal:write', id, 'echo trainloss-$((6 * 7))\\r');
    const started = Date.now();
    while (Date.now() - started < 15000 && !text.includes('trainloss-42')) await wait(200);
    await api.invoke('terminal:kill', id);
    if (typeof stop === 'function') stop();
    return [text.includes('trainloss-42'), shell];
  });
  return results;
})()`;

// Opens the first or last model under Landmarks, which need no download, and waits for
// its Architecture view. Reports the model's name and whether a new canvas or the message
// for computers without WebGL 2 appeared.
const openLandmark = (which) => `(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const until = async (find, ms) => {
    const started = Date.now();
    let found = find();
    while (!found && Date.now() - started < ms) {
      await wait(200);
      found = find();
    }
    return found;
  };
  // The button toggles the side view, so press it only when Models is not showing.
  if (!document.querySelector('aside[aria-label="Models"]')) {
    document.querySelector('nav[aria-label="Views"] button[aria-label="Models"]').click();
  }
  const item = await until(() => {
    const sections = [...document.querySelectorAll('section')];
    const landmarks = sections.find((section) => section.querySelector('h3')?.textContent === 'Landmarks');
    const items = landmarks ? [...landmarks.querySelectorAll('li button')] : [];
    return '${which}' === 'last' ? items[items.length - 1] : items[0];
  }, 10000);
  if (!item) return { name: null, canvas: false, message: 'The Landmarks list did not appear' };
  const name = item.querySelector('span')?.textContent ?? item.title;
  const earlier = new Set(document.querySelectorAll('canvas, p[role="alert"], div[role="alert"]'));
  item.click();
  const shown = await until(
    () =>
      [...document.querySelectorAll('canvas, p[role="alert"], div[role="alert"]')].find(
        (element) => !earlier.has(element),
      ),
    20000,
  );
  // Time for the camera to frame the model.
  await wait(3000);
  return {
    name,
    canvas: !!shown && shown.tagName === 'CANVAS',
    message: shown && shown.tagName !== 'CANVAS' ? shown.textContent : null,
  };
})()`;

// Opens LeNet-5 and runs its pass, which needs the pass worker and the weights packed with
// the app. Reports how many steps finished and whether the packed weights were used.
const PASS_CHECK = `(async () => {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const until = async (find, ms) => {
    const started = Date.now();
    let found = find();
    while (!found && Date.now() - started < ms) {
      await wait(200);
      found = find();
    }
    return found;
  };
  if (!document.querySelector('aside[aria-label="Models"]')) {
    document.querySelector('nav[aria-label="Views"] button[aria-label="Models"]').click();
  }
  const item = await until(
    () =>
      [...document.querySelectorAll('li button')].find(
        (button) => button.querySelector('span')?.textContent === 'LeNet-5',
      ),
    10000,
  );
  if (!item) return { ok: false, detail: 'LeNet-5 is not under Landmarks' };
  item.click();
  // Until LeNet-5's tab is the active editor, the view switcher belongs to the model that
  // was open before.
  const active = await until(
    () =>
      document
        .querySelector('[role="tablist"][aria-label="Open editors"] [role="tab"][aria-selected="true"]')
        ?.textContent.includes('LeNet-5'),
    10000,
  );
  if (!active) return { ok: false, detail: 'LeNet-5 did not open' };
  const tab = await until(
    () =>
      [...document.querySelectorAll('[role="tablist"][aria-label="View"] [role="tab"]')].find(
        (element) => element.textContent === 'Pass',
      ),
    10000,
  );
  if (!tab) return { ok: false, detail: 'The Pass view did not appear' };
  tab.click();
  const steps = await until(() => {
    const buttons = [...document.querySelectorAll('[aria-label="Steps"] button')];
    return buttons.length >= 8 && buttons.every((button) => !button.disabled) ? buttons : null;
  }, 30000);
  if (!steps) {
    const buttons = [...document.querySelectorAll('[aria-label="Steps"] button')];
    const alert = document.querySelector('[role="alert"]')?.textContent;
    return {
      ok: false,
      detail:
        'The pass did not finish: ' +
        buttons.filter((button) => !button.disabled).length +
        ' of ' +
        buttons.length +
        ' steps' +
        (alert ? '. ' + alert : ''),
    };
  }
  const note = [...document.querySelectorAll('p')].find((p) => p.textContent.includes('The pass took'));
  const trained = !!note && note.textContent.includes('Trained by TrainLoss');
  return {
    ok: trained,
    detail: trained
      ? 'LeNet-5: ' + steps.length + ' steps with the packed weights'
      : 'LeNet-5 ran without the packed weights',
  };
})()`;

async function main() {
  const args = readArgs(process.argv.slice(2));
  const app = args.app ?? defaultApp();
  if (!app || !fs.existsSync(app)) {
    console.error('No packaged build found. Run `pnpm dist` first or pass --app.');
    process.exit(1);
  }
  const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'trainloss-check-'));
  const port = await freePort();
  // An unpacked Linux build has no setuid sandbox helper, and CI runners often block the
  // namespace sandbox. An AppImage finds out by itself whether the sandbox can run.
  const unpacked = process.platform === 'linux' && !app.endsWith('.AppImage');
  const extra = unpacked ? ['--no-sandbox'] : [];
  const child = spawn(
    app,
    [...extra, `--user-data-dir=${userData}`, `--remote-debugging-port=${port}`],
    {
      stdio: ['ignore', 'ignore', 'pipe'],
      detached: process.platform !== 'win32',
    },
  );
  // Shown when a check fails, as when a library is missing and no window opens.
  let printed = '';
  child.stderr.setEncoding('utf8').on('data', (text) => {
    printed = (printed + text).slice(-4000);
  });
  child.once('error', (error) => {
    printed += error.message;
  });
  const stop = () => {
    try {
      if (process.platform === 'win32') {
        execFileSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
      } else {
        process.kill(-child.pid, 'SIGKILL');
      }
    } catch {
      // Already gone.
    }
  };
  const timer = setTimeout(() => {
    console.error(`The checks did not finish within ${TIMEOUT_MS / 1000} seconds`);
    stop();
    process.exit(1);
  }, TIMEOUT_MS);

  let failed = true;
  try {
    const socket = await connect(port);
    const { send, evaluate, errors } = client(socket);
    for (let attempt = 0; attempt < 100; attempt += 1) {
      if (await evaluate(`!!document.querySelector('nav[aria-label="Views"]')`)) break;
      await wait(200);
    }
    const results = await evaluate(CHECKS);
    await send('Runtime.enable');
    for (const which of ['first', 'last']) {
      errors.length = 0;
      const view = await evaluate(openLandmark(which));
      const renderErrors = errors.filter((text) => /THREE|WebGL|shader/i.test(text));
      results.push({
        name: '3d-view',
        ok: view.canvas && renderErrors.length === 0,
        detail: view.canvas
          ? `${view.name}${renderErrors.length ? `: ${renderErrors[0]}` : ''}`
          : `${view.name ?? ''}${view.name ? ': ' : ''}${view.message ?? 'Nothing appeared'}`,
      });
    }
    const pass = await evaluate(PASS_CHECK);
    results.push({ name: 'pass', ok: pass.ok, detail: pass.detail });
    for (const result of results) {
      const counts = result.ok || (result.name === '3d-view' && !args.requireWebgl);
      console.log(
        `${result.ok ? 'pass' : counts ? 'note' : 'FAIL'}  ${result.name.padEnd(10)}${result.detail}`,
      );
    }
    failed = results.some(
      (result) => !result.ok && (result.name !== '3d-view' || args.requireWebgl),
    );
    if (args.screenshot) {
      const shot = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(args.screenshot, Buffer.from(shot.result.data, 'base64'));
    }
    socket.close();
  } catch (error) {
    console.error(error.message);
  } finally {
    clearTimeout(timer);
    stop();
    await wait(1000);
    fs.rmSync(userData, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
  }
  if (failed && printed.trim()) console.error(`\nThe app printed:\n${printed.trim()}`);
  process.exit(failed ? 1 : 0);
}

void main();
