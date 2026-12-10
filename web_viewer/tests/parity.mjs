// Replays checkpoints with the viewer's own policy.js in Node (MuJoCo WASM +
// onnxruntime-web) and compares each rollout with the archived CPU replay of
// validation/eval_policy.py (qpos stored in checkpoints/*/checkpoints/eval_cpu_metrics.json).
//
//   cd web_viewer && npm install && npm test            # every checkpoint in policies.json
//   node tests/parity.mjs dm_mm_neutral add_ll_sad      # a subset
//
// Fails when a rollout falls or leaves the CPU replay by more than 1e-3 in any
// qpos value. Measured on Linux, 2026-10-22: 32/32 pass, max error 8.4e-4
// (dm_ll_relaxed; the parked props of the interactive model shift the last bits).

import fs from 'node:fs';
import path from 'node:path';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { Controller } from '../policy.js';

const ROOT = path.resolve(import.meta.dirname, '../..');
const read = (p) => fs.readFileSync(path.join(ROOT, p));

ort.env.wasm.numThreads = 1;
const mujoco = await loadMujoco();
const manifest = JSON.parse(read('web_viewer/policies.json'));
const ids = process.argv.slice(2);
const policies = ids.length ? manifest.policies.filter((p) => ids.includes(p.id)) : manifest.policies;

let failed = 0;
for (const p of policies) {
  const meta = JSON.parse(read(p.metadata));
  const files = { meta, xml: read(meta.mjcf_file).toString(), csv: read(meta.ref_data).toString(), onnx: read(p.onnx) };
  const ctl = await Controller.create(mujoco, ort, files, { interactive: true });  // as in the viewer
  const archived = JSON.parse(read(path.join(path.dirname(p.onnx), 'eval_cpu_metrics.json'))).qpos;

  const qpos = [];
  let minHeight = Infinity;
  for (let i = 0; i < archived.num_frames; i++) {
    await ctl.step();
    qpos.push(Array.from(ctl.data.qpos.subarray(0, ctl.nq)));
    minHeight = Math.min(minHeight, ctl.data.qpos[2]);
  }
  // Builds differ in the last bits and the gait is chaotic, so a long enough
  // rollout drifts; 10 s stays well inside the tolerance.
  let diverge = qpos.findIndex((q, i) => q.some((v, k) => Math.abs(v - archived.qpos[i][k]) > 1e-3));
  if (diverge < 0) diverge = qpos.length;
  const maxErr = Math.max(...qpos.flatMap((q, i) => q.map((v, k) => Math.abs(v - archived.qpos[i][k]))));
  const survived = minHeight > 0.4;
  if (!survived || maxErr > 1e-3) failed++;
  console.log(`${p.id.padEnd(16)} survived=${survived}  min_root_z=${minHeight.toFixed(3)}  ` +
    `steps_within_1e-3=${diverge}/${qpos.length}  max_qpos_err=${maxErr.toExponential(1)}`);
  ctl.dispose();
}
process.exit(failed ? 1 : 0);
