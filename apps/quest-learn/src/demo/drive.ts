// Development only: plays a course sign's recorded motion (the reference the shadow hands show) through the headset emulator's
// hands, so the app can be demonstrated and tested end to end without a headset. The app reads these hands exactly as
// it reads real ones; a recording made with this must say the hands are driven by recorded sign data.
import { COUNT, emptyFrame, type Frame, type V3 } from '@ashiria/engine';
import { app } from '../app-state.js';
import { handPoints, headAxes, jointMatrices, rootOf, setPose } from '../webcam/hands.js';

export interface PlayOptions {
  speed?: number;                                  // 1 = as recorded
  bend?: { finger: number; straighten: number };   // a deliberate mistake: finger 0-4 (thumb-pinky), 0-1 of the way straight
  lead?: number; tail?: number;                    // seconds of rising from and dropping back to the lap
}

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
// Hands resting in the lap, below the attempt cutter's rest height: shoulder widths from the nose (x right, y up, z forward).
const LAP: [V3, V3] = [[0.45, -2.7, 0.7], [-0.45, -2.7, 0.7]];

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);

/** Straightens one finger partway: its joints swing towards the line from the wrist through its knuckle. */
function straighten(rel: number[][], finger: number, amount: number): number[][] {
  const out = rel.map((p) => p.slice());
  const chain = FINGERS[finger];
  const base = rel[chain[0]];
  const dir = base.map((v, i) => v - rel[0][i]);
  const len = Math.hypot(...dir) || 1;
  let along = 0;
  for (let k = 1; k < chain.length; k++) {
    along += Math.hypot(...rel[chain[k]].map((v, i) => v - rel[chain[k - 1]][i]));
    const straight = base.map((v, i) => v + (dir[i] / len) * along);
    out[chain[k]] = rel[chain[k]].map((v, i) => lerp(v, straight[i], amount));
  }
  return out;
}

interface Track {
  frames: number; fps: number;
  present(t: number, s: number): boolean;
  wrist(t: number, s: number): number[];
  rel(t: number, s: number): number[][];
}

/** The sign's reference take as the shadow hands show it (cut like a live attempt), else its coach clip. */
function trackOf(id: string): Track | null {
  const ref = app.pack?.signs.get(id);
  const seg = ref?.takes[ref.shadowTake]?.segment;
  if (seg) return {
    frames: seg.length, fps: seg.fps,
    present: (t, s) => seg.present[t * 2 + s] > 0.5,
    wrist: (t, s) => [0, 1, 2].map((i) => seg.wristPos[(t * 2 + s) * 3 + i]),
    rel: (t, s) => Array.from({ length: COUNT }, (_, j) => [0, 1, 2].map((i) => seg.handRel[((t * 2 + s) * COUNT + j) * 3 + i])),
  };
  const pose = app.pack?.coach.get(id);
  return pose ? {
    frames: pose.frames, fps: pose.fps,
    present: (t, s) => pose.present[t][s] > 0, wrist: (t, s) => pose.wrist_pos[t][s], rel: (t, s) => pose.hand_rel[t][s],
  } : null;
}

/** Plays sign `id` with the emulator's hands: up from the lap, the sign, back down. */
export async function playSign(id: string, opts: PlayOptions = {}): Promise<void> {
  const device = (window as any).IWER_DEVICE;
  const track = trackOf(id);
  if (!device || !track) throw new Error(`No emulator or no recorded motion for ${id}`);
  const { speed = 1, lead = 0.6, tail = 0.6 } = opts;
  device.primaryInputMode = 'hand';
  const hands = [device.hands.right, device.hands.left];
  const frames = Array.from({ length: track.frames }, (_, t) => t);
  // A one-handed sign uses only the signing hand; a recording's resting hand would read as a second sign.
  const oneHanded = app.pack?.catalogue.find((c) => c.id === id)?.tags.hands === 'one';
  const used = [0, 1].map((s) => (s === 0 || !oneHanded) && frames.some((t) => track.present(t, s)));
  const first = [0, 1].map((s) => frames.findIndex((t) => track.present(t, s)));
  const last = [0, 1].map((s) => track.frames - 1 - [...frames].reverse().findIndex((t) => track.present(t, s)));
  const frame: Frame = emptyFrame();
  const clip = track.frames / track.fps / speed;
  const total = lead + clip + tail;

  // A hand at frame `t` (or the nearest frame it was seen), moved `toLap` of the way to the lap.
  const place = (s: number, t: number, toLap: number) => {
    const k = Math.min(Math.max(t, first[s]), last[s]);
    let rel = track.rel(k, s);
    if (opts.bend && s === 0) rel = straighten(rel, opts.bend.finger, opts.bend.straighten);
    const w = track.wrist(k, s);
    const lap = LAP[s];
    for (let i = 0; i < 3; i++) frame.wristPos[s * 3 + i] = lerp(w[i], lap[i], toLap);
    for (let j = 0; j < COUNT; j++) for (let i = 0; i < 3; i++) frame.handRel[(s * COUNT + j) * 3 + i] = rel[j][i];
    frame.present[s] = 1;
  };

  const seenAt = [...first];
  await new Promise<void>((done) => {
    const start = performance.now();
    const tick = () => {
      const now = (performance.now() - start) / 1000;
      const inClip = (now - lead) * speed * track.fps;
      for (const s of [0, 1]) {
        if (!used[s]) { frame.present[s] = 0; continue; }
        if (now < lead) place(s, first[s], 1 - ease(now / lead));
        else if (now < lead + clip) {
          // Where the clip lost this hand for a moment, keep it where it was last seen rather than dropping it.
          const t = Math.min(Math.floor(inClip), track.frames - 1);
          if (track.present(t, s)) seenAt[s] = t;
          place(s, seenAt[s], 0);
        } else place(s, last[s], ease(Math.min(1, (now - lead - clip) / tail)));
      }
      const head: V3 = [device.position.x, device.position.y, device.position.z];
      const axes = headAxes(device.quaternion);
      hands.forEach((hand: any, s: number) => {
        if (!used[s]) { if (hand.connected) hand.connected = false; return; }
        if (!hand.connected) hand.connected = true;
        setPose(hand, jointMatrices(handPoints(frame, s, head, axes, app.settings.shoulderWidth), s === 0, rootOf(hand)));
      });
      if (now < total) requestAnimationFrame(tick);
      else done();
    };
    requestAnimationFrame(tick);
  });
}

/** Lowers both emulated hands out of sight, as a signer rests between signs. */
export function restHands(): void {
  const device = (window as any).IWER_DEVICE;
  for (const hand of [device?.hands.right, device?.hands.left]) if (hand?.connected) hand.connected = false;
}
