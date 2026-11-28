// The emulator's hands, posed from engine frames (body-centred hands) as WebXR's 25 joints in front of the emulated
// head, where a Quest would report them. Shared by the webcam preview and the scripted demo (development only).
import { NOSE_OFFSET, type Frame, type V3 } from '@ashiria/engine';

const JOINTS = ['wrist', 'thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip',
  ...['index-finger', 'middle-finger', 'ring-finger', 'pinky-finger'].flatMap((f) =>
    ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'].map((b) => `${f}-${b}`))];
// Each WebXR joint's MediaPipe landmark. MediaPipe has no finger metacarpals: those sit a quarter of the way from
// the wrist to the knuckle.
const SOURCE: (number | [number, number])[] = [0, 1, 2, 3, 4, [0, 5], 5, 6, 7, 8, [0, 9], 9, 10, 11, 12,
  [0, 13], 13, 14, 15, 16, [0, 17], 17, 18, 19, 20];
const RADIUS = [0.02, 0.019, 0.012, 0.01, 0.009, ...[0, 1, 2, 3].flatMap(() => [0.018, 0.011, 0.009, 0.008, 0.007])];
// Along each finger: the joint a bone points to (for the joint's orientation); tips point on from their parent.
const NEXT = [10, 2, 3, 4, -1, 6, 7, 8, 9, -1, 11, 12, 13, 14, -1, 16, 17, 18, 19, -1, 21, 22, 23, 24, -1];
// The emulator stores right-hand poses as mirrored left-hand ones; this is its mirror, which undoes itself.
const MIRROR = [1, -1, -1, 0, -1, 1, 1, 0, -1, 1, 1, 0, -1, 1, 1, 1];

const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => mul(a, 1 / Math.max(Math.hypot(...a), 1e-9));

/** The emulated head's level axes in WebXR coordinates: right, up, forward (the app's frame turns with yaw only). */
export function headAxes(q: { x: number; y: number; z: number; w: number }): [V3, V3, V3] {
  // Forward is -z rotated by the head's quaternion, flattened onto the floor.
  const { x, y, z, w } = q;
  const f: V3 = [-(2 * (x * z + w * y)), 0, -(1 - 2 * (x * x + y * y))];
  const forward = unit(f);
  return [[-forward[2], 0, forward[0]], [0, 1, 0], forward];
}

/** The 21 hand points of slot `s` in WebXR world coordinates, placed where a Quest would see them. */
export function handPoints(frame: Frame, s: number, head: V3, axes: [V3, V3, V3], shoulderWidth: number): V3[] {
  // Body frame (x the signer's right, y up, z forward) to WebXR world.
  const world = (v: V3): V3 => add(add(mul(axes[0], v[0]), mul(axes[1], v[1])), mul(axes[2], v[2]));
  const origin = add(head, world(NOSE_OFFSET));
  const w = frame.wristPos, h = frame.handRel;
  const wrist = add(origin, world(mul([w[s * 3], w[s * 3 + 1], w[s * 3 + 2]], shoulderWidth)));
  return Array.from({ length: 21 }, (_, j) => add(wrist, world([h[(s * 21 + j) * 3], h[(s * 21 + j) * 3 + 1], h[(s * 21 + j) * 3 + 2]])));
}

/** A tracked input's root transform: where the emulator keeps it (its own panel can move it), as a rotation and a
 * position, so joints can be measured from it. */
export interface Root { p: V3; r: [V3, V3, V3] } // r: the root's x, y, z axes in world coordinates

export function rootOf(hand: any): Root {
  const { x, y, z, w } = hand.quaternion;
  return {
    p: [hand.position.x, hand.position.y, hand.position.z],
    r: [[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
      [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
      [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]],
  };
}

/** WebXR joint transforms relative to the hand's root: -z along the bone towards the tip, +y out of the back of
 * the hand. */
export function jointMatrices(p21: V3[], right: boolean, root: Root): Float32Array[] {
  const local = (v: V3): V3 => [dot(root.r[0], v), dot(root.r[1], v), dot(root.r[2], v)];
  const pts = SOURCE.map((src) => (typeof src === 'number' ? p21[src] : add(p21[src[0]], mul(sub(p21[src[1]], p21[src[0]]), 0.25))));
  // Out of the palm: index knuckle × little-finger knuckle for a right hand; the left hand is its mirror image.
  const palm = mul(unit(cross(sub(p21[5], p21[0]), sub(p21[17], p21[0]))), right ? 1 : -1);
  return pts.map((p, k) => {
    const along = unit(NEXT[k] >= 0 ? sub(pts[NEXT[k]], p) : sub(p, pts[k - 1]));
    const zAxis = mul(along, -1);
    // +y out of the back: the back of the hand for the fingers; for the thumb (joints 1-4), whose nail faces
    // sideways, across the bone and the palm normal, leaning a little to the back (as in the emulator's own poses).
    let yAxis = k >= 1 && k <= 4 ? add(mul(cross(along, palm), right ? 1 : -1), mul(palm, -0.2)) : mul(palm, -1);
    yAxis = unit(sub(yAxis, mul(zAxis, dot(yAxis, zAxis))));
    const xAxis = cross(yAxis, zAxis);
    const m = new Float32Array([...local(xAxis), 0, ...local(yAxis), 0, ...local(zAxis), 0, ...local(sub(p, root.p)), 1]);
    if (right) for (let i = 0; i < 16; i++) m[i] *= MIRROR[i];
    return m;
  });
}

export function setPose(hand: any, matrices: Float32Array[]): void {
  const key = Object.getOwnPropertySymbols(hand).find((s) => s.description === '@iwer/xr-hand-input');
  if (!key) throw new Error('This version of the headset emulator has no hand poses to set.');
  const store = hand[key];
  // Both hands share one table of poses, so each needs a pose of its own.
  const id = `ashiria-${hand.inputSource?.handedness ?? 'hand'}`;
  const pose = (store.poses[id] ??= { jointTransforms: {} });
  JOINTS.forEach((name, k) => { pose.jointTransforms[name] = { offsetMatrix: matrices[k], radius: RADIUS[k] }; });
  if (hand.poseId !== id) hand.poseId = id;
  hand.setPinchValueImmediate?.(0);
  hand.updateHandPose();
}
