// Short impact sounds, synthesized with WebAudio as in artichar_web: no
// audio files to download. Browsers start audio only after a user gesture,
// so sounds stay silent until the first click, key or XR session.

let ctx = null;
const last = {};
const MIN_GAP = { hit: 0.06, thud: 0.5, pop: 0.05 };  // s between two plays of a sound

export function unlockAudio() {
  ctx ??= new AudioContext();
  if (ctx.state === 'suspended') ctx.resume();
}
for (const e of ['pointerdown', 'keydown']) addEventListener(e, unlockAudio, { once: true });

// A pitch sweep from f0 to f1 Hz over `length` s, with an optional noise click.
function sweep(type, f0, f1, length, volume, click = 0) {
  const t = ctx.currentTime, osc = ctx.createOscillator(), gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(f0, t);
  osc.frequency.exponentialRampToValueAtTime(f1, t + length * 0.8);
  gain.gain.setValueAtTime(volume, t);
  gain.gain.exponentialRampToValueAtTime(0.0005, t + length);
  osc.connect(gain).connect(ctx.destination);
  osc.start(t);
  osc.stop(t + length);
  if (!click) return;
  const n = Math.floor(ctx.sampleRate * 0.02), buffer = ctx.createBuffer(1, n, ctx.sampleRate), d = buffer.getChannelData(0);
  for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (n * 0.35));
  const src = ctx.createBufferSource(), g = ctx.createGain();
  src.buffer = buffer;
  g.gain.value = click * volume;
  src.connect(g).connect(ctx.destination);
  src.start(t);
}

// hit: a hand or a prop strikes the character; thud: the character falls;
// pop: a throw. volume in [0, 1].
export function play(name, volume = 1) {
  if (!ctx || ctx.state !== 'running') return;
  const now = ctx.currentTime;
  if (now - (last[name] ?? -1) < MIN_GAP[name]) return;
  last[name] = now;
  if (name === 'hit') sweep('triangle', 300, 110, 0.18, 0.55 * volume, 0.4);
  if (name === 'thud') sweep('sine', 75, 28, 0.3, 0.9 * volume);
  if (name === 'pop') sweep('sine', 520, 180, 0.1, 0.4 * volume, 0.3);
}
