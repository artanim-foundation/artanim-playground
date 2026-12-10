// Prepares the character GLBs shipped in web_viewer/assets/.
//
// The source GLBs are Character Creator 4 exports (via Unity). This script bakes
// the fixes they need so the viewer can load them as they are, then compresses
// them (WebP textures, at most 2048 px, meshopt geometry):
//   - body: alpha-tested so the eyelash quads do not render as dark patches;
//     an atlas without alpha (LL, JPEG) gets one from texture darkness
//   - eyes without a colour texture (LL) get the iris atlas
//   - clothes and hair on a single shared 0.5 roughness (LL) are made matte
//   - fingers get a relaxed curl instead of the stiff T-pose
//
//   cd web_viewer && npm install --no-save @gltf-transform/core@4 @gltf-transform/functions@4 \
//     @gltf-transform/extensions@4 meshoptimizer sharp
//   node tools/prepare_glb.mjs <in.glb> <out.glb> [iris.jpg]

import fs from 'node:fs';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { dedup, meshopt, prune, textureCompress } from '@gltf-transform/functions';
import { MeshoptEncoder } from 'meshoptimizer';
import sharp from 'sharp';

const [input, output, irisPath] = process.argv.slice(2);
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(input);
const root = doc.getRoot();

const materialOf = (re) => root.listMeshes().find((m) => re.test(m.getName()))?.listPrimitives()[0].getMaterial();
const body = materialOf(/CC_Game_Body/);
const eye = materialOf(/CC_Base_Eye/);

// Body atlas: lash quads sit in a known CC4 UV box. Without an alpha channel,
// dark pixels there (lash strands) become transparent.
const tex = body.getBaseColorTexture();
const { data, info } = await sharp(Buffer.from(tex.getImage())).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
if (tex.getMimeType() === 'image/jpeg') {
  const { width: w, height: h } = info;
  for (let y = Math.floor(0.395 * h); y < Math.ceil(0.54 * h); y++) {
    for (let x = Math.floor(0.285 * w); x < Math.ceil(0.42 * w); x++) {
      const i = (y * w + x) * 4;
      if (data[i] + data[i + 1] + data[i + 2] < 240) data[i + 3] = 0;
    }
  }
}
tex.setImage(await sharp(data, { raw: info }).png().toBuffer()).setMimeType('image/png');
body.setAlphaMode('MASK').setAlphaCutoff(0.5);

if (!eye.getBaseColorTexture() && irisPath) {
  const iris = doc.createTexture('iris').setImage(fs.readFileSync(irisPath)).setMimeType('image/jpeg');
  eye.setBaseColorTexture(iris).setBaseColorFactor([1, 1, 1, 1]);
}

for (const m of root.listMaterials()) {
  m.setDoubleSided(true);
  if (m !== body && m !== eye && m.getRoughnessFactor() === 0.5 && !m.getMetallicRoughnessTexture()) {
    m.setRoughnessFactor(0.9).setMetallicFactor(0);
  }
}

// Relaxed fingers. For each phalanx, find by probing which local axis and sign
// moves the fingertip down (towards the palm in this palms-down T-pose), then
// curl about it. Distal joints reuse their finger's decision.
const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const ANGLES = { finger: [0, 0.35, 0.55, 0.45], thumb: [0, 0.18, 0.3, 0.24] };
const axisQuat = ([x, y, z], a) => [x * Math.sin(a / 2), y * Math.sin(a / 2), z * Math.sin(a / 2), Math.cos(a / 2)];
const mul = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
  aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz,
];
const tipY = (node) => { let n = node; while (n.listChildren().length) n = n.listChildren()[0]; return n.getWorldMatrix()[13]; };

const phalanges = root.listNodes().flatMap((node) => {
  const m = node.getName().match(/(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)([123])$/);
  return m ? [{ node, finger: m[1] + m[2], joint: +m[3], thumb: m[2] === 'Thumb' }] : [];
});
const decided = {};
for (const p of phalanges) {
  if (!p.node.listChildren().length) continue;
  const rest = p.node.getRotation();
  const y0 = tipY(p.node);
  let best = null;
  for (let a = 0; a < 3; a++) for (const s of [1, -1]) {
    p.node.setRotation(mul(rest, axisQuat(AXES[a], 0.3 * s)));
    const dy = tipY(p.node) - y0;
    if (!best || dy < best.dy) best = { a, s, dy };
  }
  p.node.setRotation(rest);
  decided[p.finger + p.joint] = best;
}
for (const p of phalanges) {
  const d = decided[p.finger + p.joint] ?? decided[p.finger + 2] ?? decided[p.finger + 1];
  const angle = (p.thumb ? ANGLES.thumb : ANGLES.finger)[p.joint] * d.s;
  p.node.setRotation(mul(p.node.getRotation(), axisQuat(AXES[d.a], angle)));
}

await doc.transform(
  dedup(),
  prune(),
  textureCompress({ encoder: sharp, targetFormat: 'webp', resize: [2048, 2048] }),
  meshopt({ encoder: MeshoptEncoder, level: 'medium' }),
);
await io.write(output, doc);
console.log(`${output}: ${(fs.statSync(output).size / 1e6).toFixed(1)} MB, ${phalanges.length} finger joints curled`);
