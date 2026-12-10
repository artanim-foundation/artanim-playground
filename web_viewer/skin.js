// Draws the MuJoCo character: the skinned GLB driven by the physics bodies, or
// the physics geoms themselves.
//
// MuJoCo is Z-up, three.js is Y-up: (x, y, z) -> (-x, z, y). This map is a
// proper rotation, so a MuJoCo quaternion maps to (-x, z, y, w).

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

export const MJ_TO_THREE = new THREE.Matrix4().set(-1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
export const toThree = (a, i, out) => out.set(-a[i], a[i + 2], a[i + 1]);
export const toMj = (v, a, i) => { a[i] = -v.x; a[i + 1] = v.z; a[i + 2] = v.y; };
// The 180 degrees about local Z puts the GLB root bone in the MuJoCo root frame.
const Z180 = new THREE.Quaternion(0, 0, 1, 0);
const toThreeQuat = (q, i, out) => out.set(-q[i + 1], q[i + 3], q[i + 2], q[i]).multiply(Z180);

export async function loadGlb(url, onProgress) {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const { scene } = await loader.loadAsync(url, onProgress);
  scene.traverse((o) => {
    if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; }
    if (o.isBone) o.userData.rest = [o.position.clone(), o.quaternion.clone()];
  });
  return scene;
}

// Drives GLB bones from MuJoCo bodies with the same name (GLB "MM:Hips" or
// "MMHips" for body "MM.Hips"). The root bone takes the body pose; every other
// bone takes the body's rotation since the T-pose applied to its T-pose
// orientation, so bone and body frames need not agree.
export class SkinSync {
  constructor(glb, mujoco, model) {
    const bones = new Map();
    glb.traverse((o) => {
      if (!o.isBone) return;
      o.position.copy(o.userData.rest[0]);  // back to the bind pose if the GLB was played before
      o.quaternion.copy(o.userData.rest[1]);
      bones.set(o.name.replace(/[.:]/g, ''), o);
    });
    glb.updateMatrixWorld(true);
    this.pairs = [];
    for (let b = 1; b < model.nbody; b++) {
      const bone = bones.get(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY.value, b)?.replace(/[.:]/g, ''));
      if (bone) this.pairs.push({ body: b, bone, initMjInv: new THREE.Quaternion(), initGlb: new THREE.Quaternion() });
    }
    this.q = new THREE.Quaternion();
    this.parentQ = new THREE.Quaternion();
    this.pos = new THREE.Vector3();
  }

  // Call with the model in its T-pose (qpos0), the pose the GLB is bound in.
  capture(data) {
    for (const p of this.pairs) {
      toThreeQuat(data.xquat, p.body * 4, p.initMjInv).invert();
      p.bone.getWorldQuaternion(p.initGlb);
    }
  }

  update(data) {
    const [root] = this.pairs;
    for (const p of this.pairs) {
      toThreeQuat(data.xquat, p.body * 4, this.q);
      if (p !== root) this.q.multiply(p.initMjInv).multiply(p.initGlb);
      p.bone.parent.getWorldQuaternion(this.parentQ);
      p.bone.quaternion.copy(this.parentQ.invert().multiply(this.q));
      if (p === root) p.bone.position.copy(p.bone.parent.worldToLocal(toThree(data.xpos, p.body * 3, this.pos)));
    }
  }
}

// The physics geoms (capsules, spheres, boxes) of the bodies that keep(body)
// accepts, never the world or mocap bodies. material is a material, or a
// function of the body that returns one. Meshes live in MuJoCo coordinates under a group that rotates them to three.js;
// mesh.userData.body is the body id, for picking.
export class GeomView {
  constructor(model, material, keep = () => true) {
    this.group = new THREE.Group();
    this.group.matrixAutoUpdate = false;
    this.group.matrix.copy(MJ_TO_THREE);
    this.meshes = [];
    const s = model.geom_size;
    for (let g = 0; g < model.ngeom; g++) {
      const body = model.geom_bodyid[g];
      if (body === 0 || model.body_mocapid[body] >= 0 || !keep(body)) continue;
      const geometry = makeGeometry(model.geom_type[g], s[3 * g], s[3 * g + 1], s[3 * g + 2]);
      if (!geometry) continue;
      const mesh = new THREE.Mesh(geometry, typeof material === 'function' ? material(body) : material);
      mesh.castShadow = true;
      mesh.matrixAutoUpdate = false;
      mesh.userData = { geom: g, body };
      this.group.add(mesh);
      this.meshes.push(mesh);
    }
  }

  update(data) {
    const p = data.geom_xpos, r = data.geom_xmat;
    for (const mesh of this.meshes) {
      const g = mesh.userData.geom, i = 9 * g, j = 3 * g;
      mesh.matrix.set(r[i], r[i + 1], r[i + 2], p[j], r[i + 3], r[i + 4], r[i + 5], p[j + 1], r[i + 6], r[i + 7], r[i + 8], p[j + 2], 0, 0, 0, 1);
    }
    this.group.updateMatrixWorld(true);
  }
}

// MuJoCo geom types: 2 sphere, 3 capsule, 4 ellipsoid, 5 cylinder, 6 box.
// Capsules and cylinders run along local Z; three.js builds them along Y.
function makeGeometry(type, a, b, c) {
  switch (type) {
    case 2: return new THREE.SphereGeometry(a, 20, 12);
    case 3: return new THREE.CapsuleGeometry(a, 2 * b, 6, 16).rotateX(Math.PI / 2);
    case 4: return new THREE.SphereGeometry(1, 20, 12).scale(a, b, c);
    case 5: return new THREE.CylinderGeometry(a, a, 2 * b, 20).rotateX(Math.PI / 2);
    case 6: return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    default: return null;
  }
}
