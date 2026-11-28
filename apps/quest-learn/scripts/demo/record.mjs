// Records one scene of the demo video from the IWSDK managed browser (development only):
//   echo <scene> > scripts/demo/.scene && npx iwsdk browser run scripts/demo/record.mjs --timeout 109000
// Scenes are separate runs because a browser script may hold the browser for at most 110 s; join.sh puts them together.
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync } from 'node:fs';
import { ENSURE_XR } from './xr.js';
import { SCENES } from './scenes.js';

const W = 1920, H = 1080, FPS = 30;

export default async function run({ page, frame, cdp }) {
  const scene = readFileSync(new URL('./.scene', import.meta.url), 'utf8').trim();
  if (!SCENES[scene]) throw new Error(`unknown scene ${scene}`);
  const session = cdp ?? await page.context().newCDPSession(page);
  // Full-size app: the managed browser shows the app in a smaller frame under its own toolbar.
  await session.send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await page.addStyleTag({ content: '#workspace-runtime-frame{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important;max-width:none!important;max-height:none!important;z-index:2147483647!important;border:0!important;border-radius:0!important;transform:none!important}' });
  const f = frame ?? page;
  await f.waitForFunction(() => window.__ashiria?.demo && window.__ashiria.app.pack, null, { timeout: 30000 });
  await f.evaluate(SCENES.setup);
  if (SCENES[scene].xr) await f.evaluate(ENSURE_XR);
  if (SCENES[scene].before) await f.evaluate(SCENES[scene].before);
  await f.waitForTimeout?.(600);

  const outDir = new URL('./out/', import.meta.url).pathname;
  mkdirSync(outDir, { recursive: true });
  const ff = spawn('/opt/homebrew/bin/ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
    '-vf', `scale=${W}:${H}:flags=lanczos,format=yuv420p`, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-r', String(FPS),
    `${outDir}${scene}.mp4`], { stdio: ['pipe', 'ignore', 'pipe'] });
  let ffErr = '';
  ff.stderr.on('data', (d) => { ffErr += d; });
  const closed = new Promise((res) => ff.on('close', res));

  // Screencast frames arrive when the page repaints; a steady clock writes the newest one 30 times a second.
  let latest = null, written = 0;
  session.on('Page.screencastFrame', (e) => {
    latest = Buffer.from(e.data, 'base64');
    session.send('Page.screencastFrameAck', { sessionId: e.sessionId }).catch(() => {});
  });
  await session.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
  const clock = setInterval(() => { if (latest) { ff.stdin.write(latest); written++; } }, 1000 / FPS);

  let result;
  try {
    result = await f.evaluate(SCENES[scene].run);
  } finally {
    clearInterval(clock);
    await session.send('Page.stopScreencast').catch(() => {});
    ff.stdin.end();
    await closed;
  }
  return { scene, frames: written, seconds: written / FPS, result, ffErr };
}
