// WebXR: enter mixed reality (an immersive-ar session, the character walks in
// your room), show the controllers or tracked hands, and track them with the
// two mocap palm boxes of policy.js (HAND_BODIES): touching the character
// pauses it, as in artichar_web.
//
// Controls: pinch (tracked hands) = throw a ball; with controllers, right
// trigger = throw a ball, left trigger = next motion, right squeeze = other
// method, left squeeze = other character. A label above the left hand shows
// the policy.

import * as THREE from 'three';
import { XRControllerModelFactory } from 'three/addons/webxr/XRControllerModelFactory.js';
import { XRHandModelFactory } from 'three/addons/webxr/XRHandModelFactory.js';
import { toMj } from './skin.js';

// Palm box centre along the source's local -Z (m), as in artichar_web: from a
// wrist it reaches the fingertips, from a controller it slides down the forearm.
const FORWARD = { wrist: 0.11, grip: 0.07 };

export function setupXR(renderer, scene, { onSelect, onSqueeze, onStart, onEnd }) {
  renderer.xr.enabled = true;
  renderer.xr.setReferenceSpaceType('local-floor');
  // Shown only on a device that supports the session.
  const button = Object.assign(document.createElement('button'), { className: 'xr-button', textContent: 'Enter XR', hidden: true });
  navigator.xr?.isSessionSupported('immersive-ar').then((ok) => { button.hidden = !ok; }).catch(() => {});
  button.onclick = async () => {
    if (renderer.xr.isPresenting) return renderer.xr.getSession().end();
    const session = await navigator.xr.requestSession('immersive-ar', { optionalFeatures: ['local-floor', 'hand-tracking'] });
    await renderer.xr.setSession(session);
    button.textContent = 'Exit XR';
    session.addEventListener('end', () => { button.textContent = 'Enter XR'; });
  };

  const controllerModels = new XRControllerModelFactory();
  const handModels = new XRHandModelFactory();
  const grips = [0, 1].map((i) => {
    const grip = renderer.xr.getControllerGrip(i);
    grip.add(controllerModels.createControllerModel(grip));
    scene.add(grip);
    const hand = renderer.xr.getHand(i);
    hand.add(handModels.createHandModel(hand, 'mesh'));
    scene.add(hand);
    const controller = renderer.xr.getController(i);
    controller.addEventListener('connected', (e) => Object.assign(grip.userData, { handedness: e.data.handedness, tracked: !!e.data.hand, gamepad: e.data.gamepad }));
    controller.addEventListener('disconnected', () => Object.assign(grip.userData, { handedness: null, tracked: false, gamepad: null }));
    controller.addEventListener('selectstart', () => {
      const from = (grip.userData.tracked ? hand.joints.wrist ?? hand : grip).getWorldPosition(new THREE.Vector3());
      onSelect(grip.userData.handedness, from, grip.userData.tracked);
    });
    controller.addEventListener('squeezestart', () => onSqueeze(grip.userData.handedness));
    scene.add(controller);
    grip.userData.hand = hand;
    return grip;
  });

  const label = makeLabel();
  renderer.xr.addEventListener('sessionstart', () => onStart?.());
  renderer.xr.addEventListener('sessionend', () => onEnd?.());

  const pos = new THREE.Vector3(), quat = new THREE.Quaternion(), fwd = new THREE.Vector3();
  return {
    button,
    // Each frame: the label follows the left grip.
    update() {
      const left = grips.find((g) => g.userData.handedness === 'left');
      label.visible = !!left;
      if (left) {
        left.getWorldPosition(label.position);
        label.position.y += 0.12;
        label.quaternion.copy(renderer.xr.getCamera().quaternion);
      }
      if (!label.parent) scene.add(label);
    },
    setLabel(text) { label.userData.draw(text); },
    // Before each physics substep: move the palm boxes to the hands (the
    // controller grip, else the tracked wrist), or park them.
    moveHands(data, mocapIds) {
      grips.forEach((grip) => {
        const side = grip.userData.handedness;
        const id = side === 'left' ? mocapIds[0] : side === 'right' ? mocapIds[1] : -1;
        if (id < 0) return;
        const wrist = grip.userData.hand.joints?.wrist;
        const src = !renderer.xr.isPresenting ? null : grip.visible && !grip.userData.tracked ? grip : wrist?.visible ? wrist : null;
        if (!src) { data.mocap_pos[3 * id + 2] = -10; return; }
        src.getWorldPosition(pos);
        src.getWorldQuaternion(quat);
        pos.add(fwd.set(0, 0, -FORWARD[src === grip ? 'grip' : 'wrist']).applyQuaternion(quat));
        toMj(pos, data.mocap_pos, 3 * id);
        // three.js (x, y, z, w) to MuJoCo (w, x, y, z) through (x, y, z) -> (-x, z, y).
        data.mocap_quat.set([quat.w, -quat.x, quat.z, quat.y], 4 * id);
      });
    },
    // A short buzz on the controller of a hand that touched the character.
    pulse(side, intensity = 0.6) {
      const g = grips.find((x) => x.userData.handedness === side)?.userData.gamepad;
      g?.hapticActuators?.[0]?.pulse?.(intensity, 30);
    },
  };
}

function makeLabel() {
  const canvas = Object.assign(document.createElement('canvas'), { width: 512, height: 96 });
  const texture = new THREE.CanvasTexture(canvas);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
  sprite.scale.set(0.24, 0.045, 1);
  sprite.renderOrder = 10;
  sprite.userData.draw = (text) => {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, 512, 96);
    ctx.fillStyle = 'rgba(20, 22, 28, 0.8)';
    ctx.beginPath(); ctx.roundRect(0, 0, 512, 96, 24); ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.font = '600 40px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 256, 50);
    texture.needsUpdate = true;
  };
  return sprite;
}
