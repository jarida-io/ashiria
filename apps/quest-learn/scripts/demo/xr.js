// Shared by the demo scripts (page context): make sure the emulated headset is in an immersive session with hands.
export const ENSURE_XR = `(async () => {
  const d = window.IWER_DEVICE, { world } = window.__ashiria;
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  if (!d.activeSession) {
    world.launchXR();
    for (let i = 0; i < 50 && !d.sessionOffered && !d.activeSession; i++) await wait(100);
    if (!d.activeSession) d.grantOfferedSession();
    for (let i = 0; i < 50 && !d.activeSession; i++) await wait(100);
  }
  d.primaryInputMode = 'hand';
  return !!d.activeSession;
})()`;
