// Boxes and balls: obstacles on the character's path, and things to throw at it.
//
// MuJoCo cannot add bodies at run time, so the props are compiled with the
// character: free bodies parked out of sight, high above the floor and
// weightless (gravcomp 1), until one is used. They collide with the floor, the
// feet and the body geoms (contype 3), and with each other.
//
// Sizes and masses are random, drawn when the model is built. artichar_web also
// rescaled masses at each use; here that blew up the solver as soon as a foot
// touched a prop (the contact solver keeps constants of the built masses).

const COUNT = 8;  // per pool, alternating box and ball
const PARK = [500, 0, 5];
const rand = (a, b) => a + Math.random() * (b - a);
// Half extents or radius (m) and mass (kg) of prop i in each pool.
const SHAPES = {
  path: (i) => (i % 2
    ? { type: 'sphere', size: [rand(0.07, 0.2)], mass: rand(0.3, 3) }
    : { type: 'box', size: [rand(0.08, 0.3), rand(0.08, 0.3), rand(0.06, 0.18)], mass: rand(0.8, 6) }),
  throw: (i) => (i % 2
    ? { type: 'sphere', size: [rand(0.08, 0.25)], mass: rand(1, 6) }
    : { type: 'box', size: [rand(0.08, 0.2), rand(0.08, 0.2), rand(0.08, 0.2)], mass: rand(2, 5) }),
};
const name = (pool, i) => `prop_${pool}_${i}`;

export function propsXml() {
  return Object.entries(SHAPES).flatMap(([pool, shape], k) => Array.from({ length: COUNT }, (_, i) => {
    const { type, size, mass } = shape(i);
    return `<body name="${name(pool, i)}" pos="${PARK[0] + i} ${PARK[1] + k} ${PARK[2]}" gravcomp="1"><freejoint/>` +
      `<geom type="${type}" size="${size.map((s) => s.toFixed(3)).join(' ')}" mass="${mass.toFixed(2)}" contype="3" conaffinity="1" condim="3"/></body>`;
  })).join('\n');
}

export class Props {
  // Returns null when the model has no props.
  static find(mujoco, model, data) {
    const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, name('path', 0));
    return id < 0 ? null : new Props(mujoco, model, data);
  }

  constructor(mujoco, model, data) {
    this.model = model;
    this.data = data;
    this.pools = {};
    for (const pool of Object.keys(SHAPES)) {
      this.pools[pool] = Array.from({ length: COUNT }, (_, i) => mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, name(pool, i)));
    }
    this.all = new Set(Object.values(this.pools).flat());
  }

  has(b) { return this.all.has(b); }
  active(b) { return this.model.body_gravcomp[b] === 0; }
  qposAdr(b) { return this.model.jnt_qposadr[this.model.body_jntadr[b]]; }
  // Floor position (x, y), from qpos, so it is right before the next step too.
  xy(b) { const q = this.qposAdr(b); return [this.data.qpos[q], this.data.qpos[q + 1]]; }

  // Radius of the prop's footprint on the floor.
  radius(b) {
    const g = this.model.body_geomadr[b], s = this.model.geom_size;
    return this.model.geom_type[g] === 6 ? Math.hypot(s[3 * g], s[3 * g + 1]) : s[3 * g];
  }

  // Height of the prop's centre when it rests on the floor.
  halfHeight(b) {
    const g = this.model.body_geomadr[b];
    return this.model.geom_size[3 * g + (this.model.geom_type[g] === 6 ? 2 : 0)];
  }

  // Back to the park, at rest and weightless.
  park(b) {
    const m = this.model;
    const q = m.jnt_qposadr[m.body_jntadr[b]], v = m.jnt_dofadr[m.body_jntadr[b]];
    this.data.qpos.set(m.qpos0.subarray(q, q + 7), q);
    this.data.qvel.fill(0, v, v + 6);
    m.body_gravcomp[b] = 1;
  }

  parkAll() { for (const b of this.all) this.park(b); }

  // Body b at MuJoCo position pos, turned by yaw about Z, with velocity vel.
  spawn(b, pos, vel = [0, 0, 0], yaw = 0) {
    const m = this.model;
    const q = m.jnt_qposadr[m.body_jntadr[b]], v = m.jnt_dofadr[m.body_jntadr[b]];
    this.data.qpos.set([...pos, Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], q);
    this.data.qvel.set([...vel, 0, 0, 0], v);
    m.body_gravcomp[b] = 0;
  }

  // Let path prop b fall onto the floor at (x, y) from `height` m up.
  drop(b, x, y, height = 0.1) { this.spawn(b, [x, y, this.halfHeight(b) + height], [0, 0, 0], rand(0, Math.PI)); }

  // A box or ball (kind 'box', 'sphere', or any) of the throw pool, thrown from
  // `from` on a ballistic arc that reaches `to` at `speed` m/s on average.
  throw(from, to, speed, kind) {
    const pool = this.pools.throw.filter((b) => !kind || (this.model.geom_type[this.model.body_geomadr[b]] === 2) === (kind === 'sphere'));
    const b = pool[Math.floor(Math.random() * pool.length)];
    const d = to.map((t, i) => t - from[i]);
    const time = Math.hypot(...d) / speed;
    this.spawn(b, from, [d[0] / time, d[1] / time, d[2] / time + 0.5 * 9.81 * time], rand(0, Math.PI));
    return b;
  }
}
