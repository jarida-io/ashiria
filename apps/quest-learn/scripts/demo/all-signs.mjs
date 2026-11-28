// Every course sign played once from its reference take in the match phase: what the lesson said (dev check).
import { ENSURE_XR } from './xr.js';
export default async function run({ frame, page }) {
  const f = frame ?? page;
  await f.evaluate(ENSURE_XR);
  return await f.evaluate(async () => {
    const { world, app, LessonSystem, demo } = window.__ashiria;
    const lesson = world.getSystem(LessonSystem);
    if (!lesson.__logged) { const orig = lesson.say.bind(lesson); lesson.say = (a, b) => { (window.__said ??= []).push([a, b]); orig(a, b); }; lesson.__logged = true; }
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const out = [];
    const from = window.__batch ?? 0; let i = from;
    for (; i < app.items.length && i < from + 22; i++) {
      const it = app.items[i];
      if (it.kind !== 'sign') continue;
      app.goTo(i); app.phase = 'match'; app.misses = 0; app.changed();
      window.__said = [];
      demo.restHands(); await wait(400);
      try { await demo.playSign(it.id, { lead: 0.4, tail: 0.4 }); } catch (e) { out.push([it.id, 'ERR ' + e.message]); continue; }
      await wait(500);
      const sign = app.pack.catalogue.find((c) => c.id === it.id);
      out.push([it.id, sign.tier, sign.tags.hands, window.__said.map((x) => x[0]).join(' | ') || '(nothing)']);
    }
    window.__batch = i;
    return out.map((r) => r.join('  ')).join('\n') + `\n(next ${i} of ${app.items.length})`;
  });
}
