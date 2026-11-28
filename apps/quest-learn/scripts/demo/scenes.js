// The demo video's scenes. Each function runs inside the app's page (serialised by Playwright), so each is
// self-contained and reaches the app through the development handles on window.__ashiria and window.__ui.

const setup = () => {
  document.querySelectorAll('.demo-card').forEach((el) => el.remove()); // a closing card left by the previous scene
  if (window.__ui) return;
  const { world, app, LessonSystem } = window.__ashiria;
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const css = document.createElement('style');
  css.textContent = `
    .demo-cap{position:fixed;left:50%;top:44px;transform:translateX(-50%);max-width:74%;padding:18px 34px;border-radius:22px;
      background:rgba(10,26,34,.82);color:#fff;font:600 34px/1.3 system-ui,-apple-system,sans-serif;text-align:center;
      z-index:2147483600;transition:opacity .35s;box-shadow:0 10px 40px rgba(0,0,0,.35)}
    .demo-cap small{display:block;font-weight:500;font-size:24px;opacity:.75;margin-top:6px}
    .demo-badge{position:fixed;right:22px;bottom:18px;padding:8px 14px;border-radius:12px;background:rgba(10,26,34,.62);
      color:#e8f6f8;font:500 17px/1.3 system-ui,-apple-system,sans-serif;z-index:2147483600}
    .demo-card{position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:22px;
      background:linear-gradient(135deg,#1fb5c9 0%,#0e5f7a 55%,#0a3a5c 100%);color:#fff;text-align:center;
      font-family:system-ui,-apple-system,sans-serif;z-index:2147483647;transition:opacity .6s;padding:0 12%}
    .demo-card h1{font:800 120px/1 system-ui,-apple-system,sans-serif;margin:0;letter-spacing:-2px}
    .demo-card p{font:500 44px/1.3 system-ui,-apple-system,sans-serif;margin:0}
    .demo-card .small{font-size:26px;opacity:.85;max-width:1300px}`;
  document.head.append(css);
  const cap = Object.assign(document.createElement('div'), { className: 'demo-cap' });
  cap.style.opacity = '0';
  const badge = Object.assign(document.createElement('div'), { className: 'demo-badge' });
  document.body.append(cap, badge);
  const lesson = world.getSystem(LessonSystem);
  const say = lesson.say.bind(lesson);
  lesson.say = (a, b) => { (window.__said ??= []).push(a); say(a, b); };
  window.__ui = {
    wait,
    async caption(text, sub = '') {
      if (cap.style.opacity !== '0') { cap.style.opacity = '0'; await wait(300); }
      if (!text) return;
      cap.innerHTML = '';
      cap.append(text);
      if (sub) cap.append(Object.assign(document.createElement('small'), { textContent: sub }));
      cap.style.opacity = '1';
    },
    badge(text) { badge.textContent = text; badge.style.display = text ? '' : 'none'; },
    async card(lines, ms) {
      const el = Object.assign(document.createElement('div'), { className: 'demo-card' });
      const [title, sub, small] = lines;
      el.append(Object.assign(document.createElement('h1'), { textContent: title }));
      if (sub) el.append(Object.assign(document.createElement('p'), { textContent: sub }));
      if (small) el.append(Object.assign(document.createElement('p'), { className: 'small', textContent: small }));
      el.style.opacity = '0';
      document.body.append(el);
      await wait(30); el.style.opacity = '1';
      await wait(ms);
      return { async close() { el.style.opacity = '0'; await wait(650); el.remove(); } };
    },
    look(pitchDeg) {
      const d = window.IWER_DEVICE, a = (pitchDeg * Math.PI) / 360;
      d.quaternion.set(Math.sin(a), 0, 0, Math.cos(a)); d.fovy = Math.PI / 2;
    },
    go(id) {
      app.mode = 'practice'; app.goTo(app.items.findIndex((it) => it.id === id));
      app.phase = 'match'; app.misses = 0; app.part = 0; app.changed();
    },
  };
  window.__ui.badge("Recorded in Meta's headset emulator · hands played back from recorded signing");
};

export const SCENES = {
  setup,

  intro: {
    xr: false,
    before: () => {
      window.__ashiria.app.deleteMyData();
      document.getElementById('start-webcam')?.style.setProperty('display', 'none');
      window.__ui.badge('');
    },
    run: async () => {
      const ui = window.__ui, { world } = window.__ashiria, d = window.IWER_DEVICE;
      const card = await ui.card(['Ashiria', 'Practise Kenyan Sign Language with your own hands', 'Meta Quest · WebXR · hand tracking'], 3800);
      await card.close();
      await ui.caption('Open one link in the Quest Browser', 'No install, no account, nothing uploaded');
      await ui.wait(4200);
      await ui.caption('');
      world.launchXR();
      for (let i = 0; i < 50 && !d.sessionOffered && !d.activeSession; i++) await ui.wait(100);
      if (!d.activeSession) d.grantOfferedSession();
      for (let i = 0; i < 50 && !d.activeSession; i++) await ui.wait(100);
      d.primaryInputMode = 'hand';
      window.__ashiria.demo.restHands();
      ui.look(-20);
      ui.go('letter-a');
      ui.badge("Recorded in Meta's headset emulator · hands played back from recorded signing");
      await ui.caption('Hands only: the controllers stay down');
      await ui.wait(3500);
      await ui.caption('');
      return { inXR: !!d.activeSession };
    },
  },

  letter: {
    xr: true,
    before: () => { const ui = window.__ui; ui.look(-20); ui.go('letter-a'); window.__ashiria.demo.restHands(); },
    run: async () => {
      const ui = window.__ui, { demo } = window.__ashiria;
      window.__said = [];
      await ui.caption('Unit 1: spell your name', 'An avatar coach signs each letter, step by step');
      await ui.wait(5500);
      await ui.caption('Copy the shadow hands', 'Here the index finger is wrong…');
      await demo.playSign('letter-a', { bend: { finger: 1, straighten: 0.9 }, lead: 0.8, tail: 0.8 });
      await ui.wait(700);
      await ui.caption('Every finger is checked', 'The wrong one turns orange, with a hint');
      await ui.wait(3200);
      await ui.caption('Fix it, and the sign is matched');
      await demo.playSign('letter-a', { lead: 0.8, tail: 0.8 });
      await ui.wait(2600);
      await ui.caption('Then sign it from memory', 'The shadow hands hide');
      await ui.wait(1500);
      await demo.playSign('letter-a', { lead: 0.8, tail: 0.8 });
      await ui.wait(2800);
      await ui.caption('');
      return window.__said;
    },
  },

  everyday: {
    xr: true,
    before: () => { const ui = window.__ui; ui.look(-20); ui.go('hello'); window.__ashiria.demo.restHands(); },
    run: async () => {
      const ui = window.__ui, { demo } = window.__ashiria;
      window.__said = [];
      await ui.caption('75 signs in six units', 'Letters, numbers, everyday words, meeting people, asking again, needs');
      await ui.wait(4500);
      await demo.playSign('hello', { lead: 0.7, tail: 0.7 });
      await ui.wait(2200);
      ui.go('thank-you');
      await ui.caption('thank you');
      await ui.wait(3500);
      await demo.playSign('thank-you', { lead: 0.7, tail: 0.7 });
      await ui.wait(2200);
      ui.go('number-seven');
      await ui.caption('Two-handed signs too', 'In KSL, seven is the left fist with two fingers of the right hand');
      await ui.wait(4000);
      await demo.playSign('number-seven', { lead: 0.7, tail: 0.7 });
      await ui.wait(2600);
      await ui.caption('');
      return window.__said;
    },
  },

  phrase: {
    xr: true,
    before: () => { const ui = window.__ui; ui.look(-20); ui.go('phrase-dont-understand'); window.__ashiria.demo.restHands(); },
    run: async () => {
      const ui = window.__ui, { demo } = window.__ashiria;
      window.__said = [];
      await ui.caption('Phrases in KSL word order, sign by sign', '"I don\'t understand" is signed ME UNDERSTAND NOT');
      await ui.wait(4500);
      for (const id of ['me', 'understand', 'not']) {
        await demo.playSign(id, { lead: 0.7, tail: 0.6 });
        await ui.wait(1600);
      }
      await ui.wait(1500);
      await ui.caption('');
      return window.__said;
    },
  },

  free: {
    xr: true,
    before: () => {
      const ui = window.__ui, { app } = window.__ashiria;
      ui.look(-20); ui.go('letter-a'); app.mode = 'free'; app.changed(); window.__ashiria.demo.restHands();
      const { world, LessonSystem } = window.__ashiria;
      world.getSystem(LessonSystem).say('Sign any sign you have learned', ''); // as the Free Sign button does
    },
    run: async () => {
      const ui = window.__ui, { demo } = window.__ashiria;
      window.__said = [];
      await ui.caption('Free Sign', 'Sign anything you have learned, and Ashiria says what it saw');
      await ui.wait(3000);
      await demo.playSign('hello', { lead: 0.7, tail: 0.7 });
      await ui.wait(2600);
      await demo.playSign('number-seven', { lead: 0.7, tail: 0.7 });
      await ui.wait(2800);
      await ui.caption('');
      return window.__said;
    },
  },

  progress: {
    xr: true,
    before: () => {
      const ui = window.__ui, { world, LessonSystem } = window.__ashiria;
      ui.look(-20); ui.go('letter-a'); window.__ashiria.demo.restHands();
      world.getSystem(LessonSystem).say('Your own progress', '');
    },
    run: async () => {
      const ui = window.__ui, { app, world, LessonSystem } = window.__ashiria;
      await ui.caption('Seen, matched, recalled, then mastered over three days', 'Progress and streak stay on the headset');
      await ui.wait(3500);
      app.preview = true; app.changed();
      world.getSystem(LessonSystem).say('Week preview (simulated)', 'Shows what a week of practice looks like: learned and mastered signs and a streak. Nothing is saved.');
      await ui.caption('A simulated week of practice', 'Shown here so the growth is visible in one sitting');
      await ui.wait(4500);
      await ui.caption('');
      app.preview = false; app.changed();
      const card = await ui.card(['Ashiria', 'github.com/jarida-io/ashiria',
        "Recorded in Meta's headset emulator. The hands are played back from recorded signing, and the app checks them exactly as it checks a learner's hands on a Quest."], 6000);
      return 'done';
    },
  },
};
