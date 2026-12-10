import { Props, propsXml } from './props.js';

// Runs an Artanim Playground checkpoint: MuJoCo physics + ONNX policy.
//
// A port of validation/eval_policy.py (the CPU replay that matches the archived
// metrics). Plain ES module with no DOM use, so tests/parity.mjs runs this same
// code in Node.

// Strip mocap target bodies and their keyframe data, as eval_policy.py does,
// so the body order and the cvel observations match training.
export function stripMocap(xml) {
  return xml
    .replace(/<body[^>]*mocap="true"[^>]*>[\s\S]*?<\/body>\s*/g, '')
    .replace(/<\w+[^>]*body2="[^"]*_target"[^>]*\/>\s*/g, '')
    .replace(/\s(mpos|mquat)="[^"]*"/g, '');
}

// Reference CSV columns: frame, time, phase, pos_* (nq), vel_* (nv).
export function parseRefCsv(text) {
  const lines = text.trim().split('\n');
  const header = lines[0].split(',');
  const pos = [], vel = [];
  header.forEach((h, i) => { if (h.startsWith('pos_')) pos.push(i); else if (h.startsWith('vel_')) vel.push(i); });
  const rows = lines.slice(1).map((l) => l.split(',').map(Number));
  return { qpos: rows.map((r) => pos.map((i) => r[i])), qvel: rows.map((r) => vel.map((i) => r[i])) };
}

// Phase with positional encoding: [phase, sin(2^k 2pi phase) x4, cos(...) x4].
function phaseEncoding(ctrlStep, keyframes, out, offset) {
  const phase = Math.fround((ctrlStep % keyframes) / keyframes);
  out[offset] = phase;
  for (let k = 0; k < 4; k++) {
    const v = Math.fround(phase * Math.fround(2 * Math.PI * 2 ** k));
    out[offset + 1 + k] = Math.sin(v);
    out[offset + 5 + k] = Math.cos(v);
  }
}

// Interactive scene: two mocap palm boxes the XR hands drive (parked below
// the floor, sized as artichar_web's; they collide with nothing, app.js
// measures their distance to the body to detect touches), props (props.js), and body geoms that can collide once the character
// has fallen.
//
// In training only the feet and hands touch the floor; the other body geoms
// (the default class) have contype 0, conaffinity 0. MuJoCo only considers
// geom pairs allowed at compile time, so these geoms compile with contype 1,
// conaffinity 3, then setRagdoll(false) drops them to contype 0, conaffinity 2
// at run time: they touch nothing but the props (contype 3), as in training.
export const HAND_BODIES = ['vr_hand_left', 'vr_hand_right'];
function makeInteractive(xml) {
  const hands = HAND_BODIES.map((n) =>
    `<body name="${n}" mocap="true" pos="0 0 -10"><geom type="box" size="0.0525 0.13 0.0425" contype="0" conaffinity="0" rgba="0 0 0 0"/></body>`);
  return xml
    .replace(/(<default>\s*<geom [^>]*)contype="0" conaffinity="0"/, '$1contype="1" conaffinity="3"')
    .replace(/<\/worldbody>/, `${hands.join('\n')}\n${propsXml()}\n</worldbody>`);
}

export class Controller {
  // files: { meta, xml, csv, onnx } with xml/csv as text and onnx as bytes.
  static async create(mujoco, ort, files, { interactive = false } = {}) {
    let xml = stripMocap(files.xml);
    if (interactive) xml = makeInteractive(xml);
    const session = await ort.InferenceSession.create(files.onnx, { executionProviders: ['wasm'] });
    return new Controller(mujoco, ort, session, files.meta, xml, parseRefCsv(files.csv));
  }

  constructor(mujoco, ort, session, meta, xml, ref) {
    this.mujoco = mujoco;
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.ref = ref;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);

    const { nq, nv, nu } = this.model;
    this.nq = meta.nq ?? meta.model_dimensions?.nq ?? nq;
    this.nv = meta.nv ?? meta.model_dimensions?.nv ?? nv;
    this.nu = nu;
    this.actionScale = meta.action_scale ?? 1.0;
    this.keyframes = meta.ref_nb_keyframes;
    this.substeps = Math.round(meta.ctrl_dt / meta.sim_dt);
    this.ctrlDt = meta.ctrl_dt;
    this.simDt = meta.ctrl_dt / this.substeps;

    const BODY = mujoco.mjtObj.mjOBJ_BODY.value;
    const names = meta.observed_bodies_names ?? meta.end_effector_bodies_names;
    this.eeIds = names.map((n) => mujoco.mj_name2id(this.model, BODY, n));

    // ctrl = A-pose[7:] + action_scale * action. All joints are hinges, so the
    // Euler conversion of eval_policy.py is the identity here.
    const key = mujoco.mj_name2id(this.model, mujoco.mjtObj.mjOBJ_KEY.value, 'A-pose');
    const kq = key >= 0 ? this.model.key_qpos.subarray(key * nq, key * nq + nq) : this.model.qpos0;
    this.defaultCtrl = Float64Array.from(kq.subarray(7, 7 + nu));

    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames.find((n) => /action/.test(n)) ?? session.outputNames[0];
    this.obsSize = (this.nq - 2) + (this.nv - 6) + 6 * this.eeIds.length + 9 + nu;
    if (meta.observation_size && meta.observation_size !== this.obsSize) {
      throw new Error(`Unsupported observation layout: ${meta.observation_size} values, this viewer builds ${this.obsSize} (imitation policies only).`);
    }
    this.obs = new Float32Array(this.obsSize);
    this.prevActions = new Float32Array(nu);

    const m = this.model;
    this.ragdollGeoms = [];
    for (let g = 0; g < m.ngeom; g++) if (m.geom_contype[g] === 1 && m.geom_conaffinity[g] === 3) this.ragdollGeoms.push(g);
    this.gains = [m.actuator_gainprm.slice(), m.actuator_biasprm.slice()];
    this.props = Props.find(mujoco, m, this.data);
    this.reset();
  }

  // Ragdoll: the body collides with the floor and itself and the actuators go
  // limp (zero gains), so a fallen character lies on the floor instead of
  // sinking into it or freezing in a stiff pose. The policy pauses meanwhile.
  setRagdoll(on) {
    const m = this.model;
    for (const g of this.ragdollGeoms) {
      m.geom_contype[g] = on ? 1 : 0;
      m.geom_conaffinity[g] = on ? 3 : 2;
    }
    if (on) { m.actuator_gainprm.fill(0); m.actuator_biasprm.fill(0); }
    else { m.actuator_gainprm.set(this.gains[0]); m.actuator_biasprm.set(this.gains[1]); }
    this.ragdoll = on;
  }

  // Start from reference frame 0 with root x,y moved to (x, y).
  reset(x = 0, y = 0) {
    const { qpos, qvel } = this.data;
    this.mujoco.mj_resetData(this.model, this.data);
    qpos.set(this.ref.qpos[0].slice(0, this.nq));
    qvel.set(this.ref.qvel[0].slice(0, this.nv));
    qpos[0] = x;
    qpos[1] = y;
    this.prevActions.fill(0);
    this.ctrlStep = 0;
    this.substep = 0;
    this.setRagdoll(false);
    this.props?.parkAll();
    this.mujoco.mj_forward(this.model, this.data);
  }

  buildObs() {
    const { qpos, qvel, cvel } = this.data;
    const o = this.obs;
    let i = 0;
    for (let k = 2; k < this.nq; k++) o[i++] = qpos[k];
    for (let k = 6; k < this.nv; k++) o[i++] = qvel[k];
    for (const b of this.eeIds) for (let k = 0; k < 6; k++) o[i++] = cvel[b * 6 + k];
    phaseEncoding(this.ctrlStep, this.keyframes, o, i);
    o.set(this.prevActions, i + 9);
    return o;
  }

  // Run the policy: observe, infer, set ctrl. Paused while a ragdoll.
  async act() {
    if (this.ragdoll) return;
    const obs = this.buildObs();
    const out = await this.session.run({ [this.inputName]: new this.ort.Tensor('float32', obs, [1, obs.length]) });
    const actions = out[this.outputName].data;
    const ctrl = this.data.ctrl;
    for (let k = 0; k < this.nu; k++) ctrl[k] = this.defaultCtrl[k] + actions[k] * this.actionScale;
    this.prevActions.set(actions.subarray(0, this.nu));
    this.ctrlStep++;
  }

  // One physics step (sim_dt), running the policy first at each control step.
  // beforeStep runs just before mj_step (XR hands move mocap bodies there).
  async tick(beforeStep) {
    if (this.substep === 0) await this.act();
    beforeStep?.();
    this.mujoco.mj_step(this.model, this.data);
    this.substep = (this.substep + 1) % this.substeps;
  }

  // One control step (ctrl_dt), as validation/eval_policy.py does.
  async step(beforeStep) {
    for (let s = 0; s < this.substeps; s++) await this.tick(beforeStep);
  }

  dispose() {
    this.data.delete();
    this.model.delete();
    this.session.release?.();
  }
}
