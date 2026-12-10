// Artanim Playground web viewer: pick a policy, watch it walk, push it, throw
// things at it, enter XR.
//
// URL parameters:
//   ?policy=dm_ll_happy    start with this policy (an id of policies.json)
//   ?model=user/repo       play a checkpoint stored in a Hugging Face model repo
//   ?view=bodies           show the physics bodies instead of the character mesh

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { Controller, HAND_BODIES } from './policy.js';
import { GeomView, SkinSync, loadGlb, toMj, toThree } from './skin.js';
import { setupXR } from './xr.js';
import { play as sound, unlockAudio } from './sfx.js';

const REPO_ROOT = new URL('../', import.meta.url);  // checkpoints/ sits next to web_viewer/
const GLB_URLS = { MM: 'assets/MM.glb', LL: 'assets/LL.glb' };
const FALL_HEIGHT = 0.4;       // m, root height below which the character has fallen
const FALL_RESET_DELAY = 2.5;  // s as a ragdoll before a reset
const XR_SPAWN = [0.75, -5];   // MuJoCo x, y: 5 m in front of the player, slightly left
const XR_MAX_DISTANCE = 7;     // m from the player before the character is brought back
const PUSH = { force: 400, duration: 0.12, cue: 0.6 };  // N, s, s the arrow stays
// m: first obstacle, gap between obstacles, path width, distance behind the
// character or away from it at which one drops again, 3 to 6 m ahead.
const PATH = { lead: 1.5, spacing: 1.1, width: 1.4, behind: 1, far: 8, ahead: [3, 6] };
const PALETTE = [0xe85d4c, 0xf4a259, 0xf2c14e, 0x78c0a8, 0x5b8ec9, 0x9b6b9e, 0xd4896a, 0x6cbdb5];  // artichar_web's props

const params = new URLSearchParams(location.search);
// Private Space: same-origin files need the page's signature (see index.html).
const SIGN = params.get('__sign');
const signed = (url) => {
  const u = new URL(url, location.href);
  if (SIGN && u.origin === location.origin) u.searchParams.set('__sign', SIGN);
  return u.href;
};
const $ = (id) => document.getElementById(id);
const status = (text, error = false) => { $('status').textContent = text; $('status').classList.toggle('error', error); };
ort.env.wasm.numThreads = 1;

// --- Scene -------------------------------------------------------------------

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe9e4dc);
scene.fog = new THREE.Fog(0xe9e4dc, 15, 60);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.3;
scene.add(new THREE.HemisphereLight(0xcfe0ee, 0xf2e2d0, 0.6));
const sun = new THREE.DirectionalLight(0xffe2b8, 2.0);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.5, far: 30 });
sun.shadow.bias = -0.0003;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);

// Floor with a 1 m grid drawn in its texture (thin GL lines alias badly in a headset).
const tile = Object.assign(document.createElement('canvas'), { width: 128, height: 128 });
const ctx = tile.getContext('2d');
ctx.fillStyle = '#f2eee8';
ctx.fillRect(0, 0, 128, 128);
ctx.strokeStyle = '#c9c1b5';
ctx.lineWidth = 3;
ctx.strokeRect(0, 0, 128, 128);
const gridTexture = new THREE.CanvasTexture(tile);
gridTexture.wrapS = gridTexture.wrapT = THREE.RepeatWrapping;
gridTexture.repeat.set(400, 400);
gridTexture.anisotropy = renderer.capabilities.getMaxAnisotropy();
gridTexture.colorSpace = THREE.SRGBColorSpace;
const floorMaterial = new THREE.MeshStandardMaterial({ map: gridTexture, roughness: 1 });
const shadowMaterial = new THREE.ShadowMaterial({ opacity: 0.3 });  // in XR: shadows on the real floor
const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), floorMaterial);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.05, 200);
camera.position.set(3, 1.8, 4);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0, 1, 0);
orbit.enableDamping = true;
orbit.minDistance = 1;
orbit.maxDistance = 15;
orbit.maxPolarAngle = Math.PI / 2 - 0.05;
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

const bodyMaterial = new THREE.MeshStandardMaterial({ color: 0x3b82c4, roughness: 0.6 });
// A random colour of the palette, slightly varied, for each box and ball.
function propMaterial() {
  const color = new THREE.Color(PALETTE[Math.floor(Math.random() * PALETTE.length)]);
  color.r += (Math.random() - 0.5) * 0.1;
  color.g += (Math.random() - 0.5) * 0.1;
  color.b += (Math.random() - 0.5) * 0.1;
  return new THREE.MeshStandardMaterial({ color, roughness: 0.3 + Math.random() * 0.4, metalness: 0.1 + Math.random() * 0.2 });
}

// Fade of the whole view to the backdrop colour: a small sphere around the
// camera, so it also covers the XR view. fade(to, seconds) resolves when done.
const fadeMaterial = new THREE.MeshBasicMaterial({ color: 0xe9e4dc, side: THREE.BackSide, transparent: true, depthTest: false, depthWrite: false });
const fadeSphere = new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 8), fadeMaterial);
fadeSphere.renderOrder = 100;
camera.add(fadeSphere);
scene.add(camera);
let fading = null;  // { from, to, start, seconds, done }
function fade(to, seconds) {
  fading?.done();
  return new Promise((done) => { fading = { from: fadeMaterial.opacity, to, start: performance.now() / 1000, seconds, done }; });
}
function updateFade() {
  if (!fading) return;
  const k = Math.min(1, (performance.now() / 1000 - fading.start) / fading.seconds);
  fadeMaterial.opacity = fading.from + (fading.to - fading.from) * k * k * (3 - 2 * k);
  fadeSphere.visible = fadeMaterial.opacity > 0.001;
  if (k === 1) { const { done } = fading; fading = null; done(); }
}

// The push cue: an arrow along the force whose tip touches the clicked point,
// and a ring there. Seen from the camera that pushed, the arrow points away.
const cueMaterial = new THREE.MeshBasicMaterial({ color: 0xc2410c, depthTest: false, transparent: true });
const ARROW_LENGTH = 0.7;
const arrow = new THREE.Group();
arrow.add(
  new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, ARROW_LENGTH - 0.15, 12).translate(0, (ARROW_LENGTH - 0.15) / 2, 0), cueMaterial),
  new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.15, 16).translate(0, ARROW_LENGTH - 0.075, 0), cueMaterial),
);
const ring = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.065, 32), cueMaterial);
for (const o of [...arrow.children, ring]) o.renderOrder = 5;
arrow.visible = ring.visible = false;
scene.add(arrow, ring);
const UP = new THREE.Vector3(0, 1, 0);

// --- State -------------------------------------------------------------------

let mujoco, manifest;
let ctl = null;           // Controller of the policy playing now
let mocapIds = [-1, -1];  // XR hand mocap ids in ctl.model
let skin = null;          // { glb, sync } of the character mesh, or null
let geoms = null;         // GeomView of the physics bodies
let propView = null;      // GeomView of the boxes and balls
let showBodies = params.get('view') === 'bodies';
let busy = false;         // a control step is running
let simClock = 0;         // simulation time, in the clock of the animation loop
let pushUntil = -1, pushBody = -1;
let cue = null;           // { body, offset, dir, start } of the arrow
let fallenSince = 0;
let resetting = false;    // a fade-out, reset, fade-in is running
let resetPending = false; // reset asked for during a control step
let obstacles = false;    // keep boxes and balls on the character's path
let bundled = true;       // playing a policy of policies.json (not the visitor's own)
const selection = { skeleton: 'MM', method: 'DeepMimic', motion: 'Neutral' };
const glbCache = {};
const xr = setupXR(renderer, scene, {
  onSelect: (hand, from, tracked) => (tracked || hand === 'right' ? throwProp(from, 'sphere') : cycle('motion')),
  onSqueeze: (hand) => cycle(hand === 'left' ? 'skeleton' : 'method'),
  onStart: () => { unlockAudio(); passthrough(true); reset(); },
  onEnd: () => { passthrough(false); reset(); },
});
// Inside the Hugging Face page the viewer runs in an iframe that may not grant
// WebXR; the full page always does.
if (self !== top) {
  $('xr').append(Object.assign(document.createElement('a'), { href: location.href, target: '_blank', className: 'xr-button', textContent: 'Open full page for XR' }));
} else {
  $('xr').append(xr.button);
}

// In XR the room replaces the backdrop; the floor keeps only the shadows.
function passthrough(on) {
  scene.background = on ? null : new THREE.Color(0xe9e4dc);
  scene.fog = on ? null : new THREE.Fog(0xe9e4dc, 15, 60);
  floor.material = on ? shadowMaterial : floorMaterial;
}

// --- Loading progress ---------------------------------------------------------------

// A small pill with the name of what loads and a bar: the share of bytes
// received, or a sliding bar while no size is known yet.
const loads = new Map();  // file -> [bytes received, bytes in total or 0]
function loading(text) {
  $('loading').hidden = !text;
  if (!text) return;
  $('loading-text').textContent = text;
  loads.clear();
  drawLoading();
}
function track(file, received, total) {
  loads.set(String(file), [total ? Math.min(received, total) : received, total]);
  drawLoading();
}
function drawLoading() {
  let received = 0, total = 0;
  for (const [r, t] of loads.values()) if (t) { received += r; total += t; }
  $('loading').classList.toggle('busy', !total);
  $('loading-bar').style.width = total ? `${(100 * received) / total}%` : '';
}

// --- Loading checkpoints ----------------------------------------------------------

const basename = (p) => p.split('/').pop();

// Files of one checkpoint from a lookup by file name. The metadata names the
// MJCF and CSV the policy was trained on; the ONNX is the newest in the set.
async function checkpointFiles(names, read) {
  const metaName = names.find((n) => n.endsWith('_metadata.json'));
  const onnxName = names.filter((n) => n.endsWith('.onnx')).sort().pop();
  if (!metaName || !onnxName) throw new Error('A checkpoint needs a .onnx file and its _metadata.json.');
  const meta = JSON.parse(await read(metaName, 'text'));
  const need = [basename(meta.mjcf_file), basename(meta.ref_data)];
  const missing = need.filter((n) => !names.includes(n));
  if (missing.length) throw new Error(`Also add ${missing.join(' and ')}: the metadata points at them.`);
  const [xml, csv, onnx] = await Promise.all([read(need[0], 'text'), read(need[1], 'text'), read(onnxName, 'bytes')]);
  return { meta, xml, csv, onnx };
}

async function fetchFile(url, kind) {
  const res = await fetch(signed(url));
  if (!res.ok) throw new Error(`${res.status} on ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;  // compressed size when gzipped, hence the clamp in track()
  const reader = res.body.getReader(), chunks = [];
  let received = 0;
  for (let r; !(r = await reader.read()).done;) {
    chunks.push(r.value);
    received += r.value.length;
    track(url, received, total);
  }
  const bytes = new Uint8Array(received);
  chunks.reduce((at, c) => (bytes.set(c, at), at + c.length), 0);
  return kind === 'text' ? new TextDecoder().decode(bytes) : bytes;
}

// The character mesh of a skeleton, loaded once.
function glbOf(skeleton) {
  if (GLB_URLS[skeleton]) glbCache[skeleton] ??= loadGlb(signed(GLB_URLS[skeleton]), (e) => track(GLB_URLS[skeleton], e.loaded, e.total));
  return glbCache[skeleton];
}

async function bundledFiles(policy) {
  const meta = JSON.parse(await fetchFile(new URL(policy.metadata, REPO_ROOT), 'text'));
  const [xml, csv, onnx] = await Promise.all([
    fetchFile(new URL(meta.mjcf_file, REPO_ROOT), 'text'),
    fetchFile(new URL(meta.ref_data, REPO_ROOT), 'text'),
    fetchFile(new URL(policy.onnx, REPO_ROOT), 'bytes'),
  ]);
  return { meta, xml, csv, onnx };
}

async function hubFiles(repo) {
  const res = await fetch(`https://huggingface.co/api/models/${repo}/tree/main?recursive=1`);
  if (!res.ok) throw new Error(`Hugging Face repo ${repo}: ${res.status}`);
  const paths = new Map((await res.json()).filter((e) => e.type === 'file').map((e) => [basename(e.path), e.path]));
  return checkpointFiles([...paths.keys()], (n, kind) => fetchFile(`https://huggingface.co/${repo}/resolve/main/${paths.get(n)}`, kind));
}

function localFiles(fileList) {
  const files = new Map([...fileList].map((f) => [f.name, f]));
  return checkpointFiles([...files.keys()], async (n, kind) =>
    kind === 'text' ? files.get(n).text() : new Uint8Array(await files.get(n).arrayBuffer()));
}

// --- Playing a policy -------------------------------------------------------------

// Loads everything, the character mesh included, while the current policy
// keeps playing, then swaps the new one in behind a short fade.
async function play(getFiles, label, isBundled = false, skeletonHint) {
  status(`Loading ${label}…`);
  loading(label);
  if (skeletonHint) glbOf(skeletonHint);  // in parallel with the policy files
  try {
    const files = await getFiles();
    const next = await Controller.create(mujoco, ort, files, { interactive: true });
    const skeleton = (files.meta.end_effector_bodies_names?.[0] ?? '').split('.')[0];
    const glb = await glbOf(skeleton);
    if (ctl) await fade(1, 0.15);  // the first time, the view is still covered
    while (busy) await new Promise((r) => setTimeout(r, 5));
    if (skin) scene.remove(skin.glb);
    if (geoms) scene.remove(geoms.group, propView.group);
    ctl?.dispose();
    ctl = next;
    bundled = isBundled;

    const BODY = mujoco.mjtObj.mjOBJ_BODY.value;
    mocapIds = HAND_BODIES.map((n) => ctl.model.body_mocapid[mujoco.mj_name2id(ctl.model, BODY, n)]);
    const isProp = (b) => !!ctl.props?.has(b);
    geoms = new GeomView(ctl.model, bodyMaterial, (b) => !isProp(b));
    propView = new GeomView(ctl.model, propMaterial, isProp);
    scene.add(geoms.group, propView.group);
    skin = null;
    if (glb) {
      skin = { glb, sync: new SkinSync(glb, mujoco, ctl.model) };
      mujoco.mj_resetData(ctl.model, ctl.data);  // T-pose, the pose the GLB is bound in
      mujoco.mj_forward(ctl.model, ctl.data);
      skin.sync.capture(ctl.data);
      scene.add(glb);
    }
    reset();
    status(`${label}. Policy at ${Math.round(1 / ctl.ctrlDt)} Hz, physics at ${Math.round(ctl.substeps / ctl.ctrlDt)} Hz.`);
  } catch (err) {
    console.error(err);
    status(err.message, true);
  }
  updateButtons();
  loading(null);
  $('loading').classList.remove('first');
  fade(0, ctl ? 0.4 : 0.2);
}

// During a control step the reset waits for the step's end: a policy call in
// flight would otherwise act on the new state with the old observation.
function reset() {
  if (busy) resetPending = true; else resetNow();
}

function resetNow() {
  resetPending = false;
  if (!ctl) return;
  if (renderer.xr.isPresenting) ctl.reset(...XR_SPAWN); else ctl.reset();
  pushUntil = -1;
  pushBody = -1;
  cue = null;
  if (obstacles) layPath();
  skin?.sync.update(ctl.data);
}

// Reset behind a fade of the whole view.
async function smoothReset() {
  if (resetting) return;
  resetting = true;
  await fade(1, 0.35);
  reset();
  await fade(0, 0.5);
  resetting = false;
}

const policyOf = (s) => manifest.policies.find((p) => p.skeleton === s.skeleton && p.method === s.method && p.motion === s.motion);
const describe = (p) => `${p.method} · ${p.skeleton} · ${p.motion}`;

function select(change) {
  Object.assign(selection, change);
  const policy = policyOf(selection);
  if (!policy) return;
  history.replaceState(null, '', `?policy=${policy.id}${SIGN ? `&__sign=${SIGN}` : ''}`);
  xr.setLabel(describe(policy));
  play(() => bundledFiles(policy), describe(policy), true, policy.skeleton);
}

// Next value of a selection key, for the XR controllers.
function cycle(key) {
  const values = [...new Set(manifest.policies.map((p) => p[key]))];
  select({ [key]: values[(values.indexOf(selection[key]) + 1) % values.length] });
}

// --- Panel --------------------------------------------------------------------

function buildButtons() {
  for (const [key, el] of [['skeleton', 'skeletons'], ['method', 'methods'], ['motion', 'motions']]) {
    for (const value of new Set(manifest.policies.map((p) => p[key]))) {
      const b = Object.assign(document.createElement('button'), { textContent: value });
      b.dataset.key = key;
      b.dataset.value = value;
      b.onclick = () => select({ [key]: value });
      $(el).append(b);
    }
  }
}

function updateButtons() {
  for (const b of document.querySelectorAll('button[data-key]')) {
    b.setAttribute('aria-pressed', bundled && selection[b.dataset.key] === b.dataset.value);
  }
  $('view').setAttribute('aria-pressed', showBodies || !skin);
  $('obstacles').setAttribute('aria-pressed', obstacles);
  $('view').disabled = !skin;
}

// --- Props ------------------------------------------------------------------------

// Unit vector of the character's heading on the floor, in MuJoCo x, y: where
// it walks, or where it faces when it stands still (the root's -Z axis).
function heading(d) {
  let [x, y] = [d.qvel[0], d.qvel[1]];
  if (Math.hypot(x, y) < 0.3) [x, y] = [-d.xmat[9 + 2], -d.xmat[9 + 5]];
  const n = Math.hypot(x, y) || 1;
  return [x / n, y / n];
}

// Drop path prop b about `distance` m ahead of the character, off to a random
// side, on a free spot: clear of the character and of the other props. A prop
// dropped into another one, or into a leg, would be shot out by the contact.
function dropAhead(b, distance, d = ctl.data, [hx, hy] = heading(d)) {
  const p = ctl.props, r = p.radius(b);
  for (let tries = 0; tries < 12; tries++, distance += 0.25) {
    const side = (Math.random() - 0.5) * PATH.width;
    const x = d.qpos[0] + distance * hx - side * hy, y = d.qpos[1] + distance * hy + side * hx;
    const clear = Math.hypot(x - d.qpos[0], y - d.qpos[1]) > r + 0.5 && p.pools.path.every((o) => {
      if (o === b || !p.active(o)) return true;
      const [ox, oy] = p.xy(o);
      return Math.hypot(x - ox, y - oy) > r + p.radius(o) + 0.15;
    });
    if (clear) return p.drop(b, x, y);
  }
  p.park(b);  // no room this time; rollPath tries again
}

// All path props in a row ahead of the character.
function layPath() {
  if (!ctl?.props) return;
  for (const b of ctl.props.pools.path) ctl.props.park(b);
  ctl.props.pools.path.forEach((b, i) => dropAhead(b, PATH.lead + i * PATH.spacing + Math.random() * 0.3));
}

// Each frame: a prop the character has walked past, or left far away, drops
// again ahead of it.
function rollPath(d) {
  const [hx, hy] = heading(d);
  for (const b of ctl.props.pools.path) {
    const [x, y] = ctl.props.xy(b), dx = x - d.qpos[0], dy = y - d.qpos[1];
    if (!ctl.props.active(b) || dx * hx + dy * hy < -PATH.behind || Math.hypot(dx, dy) > PATH.far) {
      dropAhead(b, PATH.ahead[0] + Math.random() * (PATH.ahead[1] - PATH.ahead[0]), d, [hx, hy]);
    }
  }
}

function toggleObstacles() {
  if (!ctl?.props) return;
  obstacles = !obstacles;
  if (obstacles) layPath(); else ctl.props.pools.path.forEach((b) => ctl.props.park(b));
  updateButtons();
}

// Throw a random box or ball at the torso from a three.js point (the camera by
// default), aimed where the character will be when it arrives.
function throwProp(from = camera.getWorldPosition(new THREE.Vector3()), kind) {
  if (!ctl?.props) return;
  const d = ctl.data, start = [0, 0, 0], speed = 5 + Math.random() * 4;
  toMj(from, start, 0);
  const target = [d.xpos[3] + (Math.random() - 0.5) * 0.3, d.xpos[4] + (Math.random() - 0.5) * 0.3, d.xpos[5] + Math.random() * 0.5];
  const time = Math.hypot(...target.map((t, i) => t - start[i])) / speed;
  target[0] += d.qvel[0] * time;
  target[1] += d.qvel[1] * time;
  // Leave from 0.4 m ahead so the prop does not fill the screen.
  const dir = target.map((t, i) => t - start[i]), n = Math.hypot(...dir);
  ctl.props.throw(start.map((s, i) => s + (0.4 * dir[i]) / n), target, speed, kind);
  sound('pop', 0.6);
}

$('train').href = signed('train.html');
$('obstacles').onclick = toggleObstacles;
$('throw').onclick = () => throwProp();

$('reset').onclick = reset;
$('view').onclick = () => { showBodies = !showBodies; updateButtons(); };
$('folder').onchange = (e) => e.target.files.length && play(() => localFiles(e.target.files), e.target.files[0].webkitRelativePath.split('/')[0] || 'your checkpoint');
addEventListener('keydown', (e) => {
  if (e.key === 'r' || e.key === 'R') reset();
  if (e.key === 'v' || e.key === 'V') $('view').click();
  if (e.key === 't' || e.key === 'T') throwProp();
  if (e.key === 'o' || e.key === 'O') toggleObstacles();
});

// Drop a folder, or several files, anywhere on the page.
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
addEventListener('drop', async (e) => {
  e.preventDefault();
  document.body.classList.remove('dragging');
  const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry()).filter(Boolean);
  const files = (await Promise.all(entries.map(readEntry))).flat();
  if (files.length) play(() => localFiles(files), entries[0].name);
});
async function readEntry(entry) {
  if (entry.isFile) return [await new Promise((ok, fail) => entry.file(ok, fail))];
  const reader = entry.createReader();
  const children = [];
  for (let batch; (batch = await new Promise((ok, fail) => reader.readEntries(ok, fail))).length;) children.push(...batch);
  return (await Promise.all(children.map(readEntry))).flat();
}

// Click (not drag) on the character: push the body under the pointer.
const raycaster = new THREE.Raycaster();
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!ctl || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  raycaster.setFromCamera(new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1), camera);
  const [hit] = raycaster.intersectObjects(geoms.meshes, false);
  if (!hit) return;
  const dir = raycaster.ray.direction.clone().setY(0).normalize();
  pushBody = hit.object.userData.body;
  toMj(dir.clone().multiplyScalar(PUSH.force), ctl.data.xfrc_applied, 6 * pushBody);
  pushUntil = simClock + PUSH.duration;
  cue = { body: pushBody, offset: hit.point.sub(toThree(ctl.data.xpos, 3 * pushBody, new THREE.Vector3())), dir, start: simClock };
});

// The cue follows the pushed body and fades out; the ring grows.
const cuePos = new THREE.Vector3();
function updateCue(d, view) {
  const age = cue ? simClock - cue.start : Infinity;
  arrow.visible = ring.visible = age < PUSH.cue;
  if (!arrow.visible) return;
  toThree(d.xpos, 3 * cue.body, cuePos).add(cue.offset);
  ring.position.copy(cuePos);
  ring.quaternion.copy(view.quaternion);
  ring.scale.setScalar(1 + 3 * age / PUSH.cue);
  arrow.position.copy(cuePos).addScaledVector(cue.dir, -ARROW_LENGTH);
  arrow.quaternion.setFromUnitVectors(UP, cue.dir);
  cueMaterial.opacity = Math.min(1, 2 * (1 - age / PUSH.cue));
}

// --- Impacts ------------------------------------------------------------------

// Each frame: a sound for each prop that starts touching the character, louder the faster it moves.
let touching = new Set();
function impacts(d) {
  const m = ctl.model, now = new Set();
  const isBody = (b) => b > 0 && m.body_mocapid[b] < 0 && !ctl.props?.has(b);
  for (let i = 0; i < d.ncon; i++) {
    const c = d.contact.get(i);
    const b1 = m.geom_bodyid[c.geom1], b2 = m.geom_bodyid[c.geom2];
    c.delete?.();
    const other = isBody(b1) && !isBody(b2) ? b2 : isBody(b2) && !isBody(b1) ? b1 : 0;
    if (!other || !ctl.props?.has(other)) continue;
    now.add(other);
    if (touching.has(other)) continue;
    const v = m.jnt_dofadr[m.body_jntadr[other]], speed = Math.hypot(d.qvel[v], d.qvel[v + 1], d.qvel[v + 2]);
    if (speed < 0.5) continue;
    sound('hit', Math.min(1, 0.35 + speed * 0.1));
  }
  touching = now;
}

// Whether an XR palm box touches a body geom of the character. The boxes
// collide with nothing (policy.js); a touch is a distance below zero. A new
// touch plays a sound and buzzes that controller.
let handsIn = [false, false];
function handTouching(c) {
  if (!renderer.xr.isPresenting) return false;
  const m = c.model, d = c.data;
  c.handGeoms ??= mocapIds.map((id) => m.body_geomadr[[...m.body_mocapid].indexOf(id)]);
  c.bodyGeoms ??= [...Array(m.ngeom).keys()].filter((g) => { const b = m.geom_bodyid[g]; return b > 0 && m.body_mocapid[b] < 0 && !c.props?.has(b); });
  const touch = c.handGeoms.map((h) => d.mocap_pos[3 * m.body_mocapid[m.geom_bodyid[h]] + 2] > -5 &&
    c.bodyGeoms.some((g) => mujoco.mj_geomDistance(m, d, h, g, 0.05, null) < 0));
  touch.forEach((t, i) => { if (t && !handsIn[i]) { sound('hit', 0.5); xr.pulse(i ? 'right' : 'left'); } });
  handsIn = touch;
  return touch[0] || touch[1];
}

// --- Loop ---------------------------------------------------------------------

// Run physics steps (sim_dt) until the simulation catches up with the wall
// clock. The policy's await yields mid-call, so each frame renders before it
// starts the next call: a frame drawn mid-call showed a half-advanced pose.
async function advance(now) {
  busy = true;
  const c = ctl;
  if (now - simClock > 0.25) simClock = now - c.simDt;  // after a stall, skip ahead instead of racing
  try {
    // A hand touching the character pauses it, as in artichar_web: the hands
    // still move and are checked each frame, the simulation clock waits.
    xr.moveHands(c.data, mocapIds);
    mujoco.mj_kinematics(c.model, c.data);  // palm boxes where the hands are now
    if (handTouching(c)) simClock = now;
    while (simClock < now && c === ctl) {
      if (resetPending) resetNow();
      if (pushBody >= 0 && simClock > pushUntil) { c.data.xfrc_applied.fill(0, 6 * pushBody, 6 * pushBody + 6); pushBody = -1; }
      await c.tick(() => xr.moveHands(c.data, mocapIds));
      simClock += c.simDt;
    }
  } catch (err) {
    console.error(err);
    status(err.message, true);
    ctl = null;
  }
  busy = false;
}

const root = new THREE.Vector3(), lastRoot = new THREE.Vector3(), head = new THREE.Vector3();
renderer.setAnimationLoop((t) => {
  const now = t / 1000;
  if (ctl) {
    const d = ctl.data;
    toThree(d.xpos, 3, root);  // body 1 is the root (Hips)

    // Fallen: go limp, lie on the floor for a while, then start again. In XR,
    // a character too far from the player starts again too.
    if (!ctl.ragdoll && d.qpos[2] < FALL_HEIGHT) { ctl.setRagdoll(true); fallenSince = now; setTimeout(() => sound('thud'), 50); }  // the root crosses FALL_HEIGHT just before the body lands
    impacts(d);
    if (ctl.ragdoll && now - fallenSince > FALL_RESET_DELAY) smoothReset();
    if (obstacles && !ctl.ragdoll && !resetting) rollPath(d);
    if (renderer.xr.isPresenting) {
      renderer.xr.getCamera().getWorldPosition(head);
      if (Math.hypot(root.x - head.x, root.z - head.z) > XR_MAX_DISTANCE) smoothReset();
    } else {
      // The orbit camera follows the character on the ground plane.
      const dx = root.x - lastRoot.x, dz = root.z - lastRoot.z;
      if (Math.hypot(dx, dz) < 2) { camera.position.x += dx; camera.position.z += dz; orbit.target.x += dx; orbit.target.z += dz; }
      else { orbit.target.set(root.x, 1, root.z); camera.position.set(root.x + 3, 1.8, root.z + 4); }
    }
    lastRoot.copy(root);

    geoms.update(d);
    geoms.group.visible = showBodies || !skin;
    propView.update(d);
    updateCue(d, renderer.xr.isPresenting ? renderer.xr.getCamera() : camera);
    if (skin) { skin.sync.update(d); skin.glb.visible = !showBodies; }
    sun.position.set(root.x + 4, 8, root.z + 5);
    sun.target.position.copy(root);
  }
  if (!renderer.xr.isPresenting) orbit.update();
  updateFade();
  xr.update();
  renderer.render(scene, camera);
  if (ctl && !busy) advance(now);
});

// For the browser console: viewer.ctl.data.qpos, viewer.scene, ...
window.viewer = { get ctl() { return ctl; }, scene, camera, renderer };

// --- Start --------------------------------------------------------------------

loading('Loading the physics engine');
[mujoco, manifest] = await Promise.all([loadMujoco(), fetch(signed('policies.json')).then((r) => r.json())]);
buildButtons();
const repo = params.get('model');
if (repo) {
  play(() => hubFiles(repo), repo);
} else {
  const start = manifest.policies.find((p) => p.id === params.get('policy')) ?? policyOf(selection);
  select({ skeleton: start.skeleton, method: start.method, motion: start.motion });
}
