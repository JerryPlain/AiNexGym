// AiNexGym: the trained policy, live. The first stage runs it in MuJoCo
// (walker.js) and hands it to the visitor; the second replays three walks of the
// same policy, one per command, as recorded in Genesis.
import * as THREE from "three";
import loadMujoco from "mujoco";
import { Policy, Walker } from "./walker.js";
import { bytes, createStage, fail, reduced, unpackMesh } from "./stage.js";

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const BLUE = 0x6fabec;
const DARK = /hip_yaw|hip_roll|el_pitch|sho_pitch|ank_pitch|head_pan/; // the servo brackets
const ICE = [new THREE.Color(1, 1, 1), new THREE.Color(1.34, 1.5, 1.62)]; // the floor, dry and slippery

const version = new URL(import.meta.url).search; // the data goes with this file
try {
  const [meta, xml, bin, mujoco] = await Promise.all([
    fetch(`demo/data/robot.json${version}`).then((r) => r.json()),
    fetch(`demo/data/robot.xml${version}`).then((r) => r.text()),
    bytes(`demo/data/robot.bin.gz${version}`),
    loadMujoco(),
  ]);
  const geometry = Object.fromEntries(Object.entries(meta.meshes).map(([k, m]) => [k, unpackMesh(bin, m)]));
  drive(meta, xml, bin, mujoco, geometry);
  replay(meta, xml, bin, mujoco, geometry);
} catch (err) {
  fail($("stage"), err);
  fail($("walks"), err);
}

// the robot's 24 links, each following its MuJoCo body
function robot(scene, geometry, bodies, tint = null) {
  const shell = new THREE.MeshStandardMaterial({ color: tint ? new THREE.Color(0xe6eaee).lerp(new THREE.Color(tint), 0.16) : 0xe6eaee, roughness: 0.42 });
  const joint = new THREE.MeshStandardMaterial({ color: 0x39424e, roughness: 0.5 });
  const parts = bodies.map((name, i) => {
    if (!geometry[name]) return null;
    const m = new THREE.Mesh(geometry[name], DARK.test(name) ? joint : shell);
    m.castShadow = m.receiveShadow = true;
    m.userData.body = i + 1;
    scene.add(m);
    return m;
  });
  return {
    meshes: parts.filter(Boolean),
    pose(data, dx = 0, dy = 0) {
      const p = data.xpos;
      const q = data.xquat;
      parts.forEach((m, i) => {
        if (!m) return;
        const b = i + 1;
        m.position.set(p[3 * b] + dx, p[3 * b + 1] + dy, p[3 * b + 2]);
        m.quaternion.set(q[4 * b + 1], q[4 * b + 2], q[4 * b + 3], q[4 * b]);
      });
    },
  };
}

// a line on the floor that grows as the robot walks
function trace(scene, color, max = 2400) {
  const pos = new Float32Array(max * 6);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
  const index = [];
  for (let i = 0; i < max - 1; i++) index.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  g.setIndex(index);
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false }));
  m.frustumCulled = false;
  m.renderOrder = -5;
  scene.add(m);
  let n = 0;
  let last = null;
  const put = (x, y, i, nx, ny) => pos.set([x + 0.006 * nx, y + 0.006 * ny, 0.0016, x - 0.006 * nx, y - 0.006 * ny, 0.0016], 6 * i);
  return {
    clear() {
      n = 0;
      last = null;
      g.setDrawRange(0, 0);
    },
    add(x, y, gap = 0.012) {
      if (last && Math.hypot(x - last[0], y - last[1]) < gap) return;
      const d = last ? Math.atan2(y - last[1], x - last[0]) : 0;
      if (n >= max) {
        pos.copyWithin(0, 6);
        n--;
      }
      put(x, y, n++, -Math.sin(d), Math.cos(d));
      last = [x, y];
      g.attributes.position.needsUpdate = true;
      g.setDrawRange(0, Math.max(0, n - 1) * 6);
    },
  };
}

// ================================================================ act one: you drive
function drive(meta, xml, bin, mujoco, geometry) {
  const box = $("stage");
  const walker = new Walker(mujoco, xml, meta, new Policy(bin, meta.net));
  const stage = createStage(box, { position: [0.94, -0.94, 0.4], target: [0, 0, 0.195], fov: 26, shadow: 0.55, distance: [0.5, 3], light: [0.5, -1.5, 1.7] });
  const { scene, camera, controls, key } = stage;
  const square = 0.25;
  const floor = stage.floor({ square, radius: 3.4 });
  const me = robot(scene, geometry, walker.bodies);
  const path = trace(scene, BLUE);
  path.clear();

  // ---------------------------------------------------------------- whose hands it is in
  let mine = false;
  const take = () => {
    if (mine) return;
    mine = true;
    walker.command = [0, 0, 0];
    $("hint").classList.add("is-done");
  };
  // until then it strolls by itself: seconds, forward m/s, turn rad/s
  const STROLL = [[5, 0.2, 0], [3.4, 0.1, 0.45], [5, 0.2, 0], [3.4, 0.1, -0.45], [4, 0.22, 0], [1.6, 0, 0]];
  let strolled = 0;

  // ---------------------------------------------------------------- the stick and the keys
  const stick = $("stick");
  const knob = $("knob");
  const held = new Set();
  let dragged = null; // [-1..1, -1..1] while the stick is held
  let axes = [0, 0];
  const KEYS = { ArrowUp: [0, 1], KeyW: [0, 1], ArrowDown: [0, -1], KeyS: [0, -1], ArrowLeft: [-1, 0], KeyA: [-1, 0], ArrowRight: [1, 0], KeyD: [1, 0] };
  const onScreen = () => {
    const r = box.getBoundingClientRect();
    return r.bottom > 120 && r.top < innerHeight - 120;
  };
  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || !onScreen()) return;
    if (KEYS[e.code]) {
      held.add(e.code);
      take();
      e.preventDefault();
    } else if (e.code === "Space" && e.target.tagName !== "BUTTON") {
      shove();
      e.preventDefault();
    }
  });
  addEventListener("keyup", (e) => held.delete(e.code));
  addEventListener("blur", () => held.clear());
  const move = (e) => {
    const r = stick.getBoundingClientRect();
    let x = ((e.clientX - r.left) / r.width) * 2 - 1;
    let y = 1 - ((e.clientY - r.top) / r.height) * 2;
    const d = Math.hypot(x, y) / 0.62;
    if (d > 1) [x, y] = [x / d, y / d];
    dragged = [clamp(x / 0.62, -1, 1), clamp(y / 0.62, -1, 1)];
  };
  stick.addEventListener("pointerdown", (e) => {
    stick.setPointerCapture(e.pointerId);
    take();
    move(e);
  });
  stick.addEventListener("pointermove", (e) => dragged && move(e));
  for (const t of ["pointerup", "pointercancel"]) stick.addEventListener(t, () => (dragged = null));

  function steer(dt) {
    const want = dragged ? [...dragged] : [0, 0];
    if (!dragged) for (const k of held) (want[0] += KEYS[k][0]), (want[1] += KEYS[k][1]);
    for (const i of [0, 1]) axes[i] += (clamp(want[i], -1, 1) - axes[i]) * Math.min(1, dt * 12);
    let [x, y] = axes;
    if (mine) {
      const f = Math.abs(y) < 0.06 ? 0 : y > 0 ? y * 0.25 : y * 0.1;
      const w = Math.abs(x) < 0.06 ? 0 : -x * 0.5;
      walker.command = [f || (w ? 0.06 : 0), 0, w];
    } else {
      strolled += dt;
      let t = strolled % STROLL.reduce((a, s) => a + s[0], 0);
      const now = STROLL.find((s) => (t -= s[0]) < 0);
      walker.command = [now[1], 0, now[2]];
      [x, y] = [-now[2] / 0.5, now[1] / 0.25];
      axes = [x * 0.6, y * 0.6];
      [x, y] = axes;
    }
    knob.style.transform = `translate(${x * 31}%, ${-y * 31}%) translate(-50%, -50%)`;
  }

  // ---------------------------------------------------------------- pushing it around
  const bump = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.056, 64), new THREE.MeshBasicMaterial({ color: 0xecba55, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
  bump.position.z = 0.003;
  scene.add(bump);
  function shove() {
    const a = walker.yaw + (Math.random() < 0.5 ? 1 : -1) * (Math.PI / 2 + (Math.random() - 0.5) * 0.8);
    walker.shove(0.35 * Math.cos(a), 0.35 * Math.sin(a));
    bump.position.set(walker.data.qpos[0], walker.data.qpos[1], 0.003);
    bump.scale.setScalar(1);
    bump.material.opacity = 0.9;
    $("hint").classList.add("is-done");
  }
  $("shove").addEventListener("click", shove);

  let slick = false;
  $("ice").addEventListener("click", () => {
    slick = !slick;
    walker.friction = slick ? 0.3 : 1; // the slipperiest floor of training
    $("ice").classList.toggle("is-on", slick);
    $("ice").setAttribute("aria-pressed", slick);
  });

  // take hold of the robot and pull: a spring from the grip to the pointer
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const canvas = stage.renderer.domElement;
  const aim = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(ndc, camera);
  };
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.0022, 0.0022, 1, 12).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xecba55 }));
  const dots = [0, 1].map(() => new THREE.Mesh(new THREE.SphereGeometry(0.008, 20, 14), band.material));
  for (const m of [band, ...dots]) {
    m.visible = false;
    scene.add(m);
  }
  let grip = null;
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      aim(e);
      const hit = ray.intersectObjects(me.meshes, false)[0];
      if (!hit) return;
      controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      const normal = camera.getWorldDirection(new THREE.Vector3());
      grip = { mesh: hit.object, local: hit.object.worldToLocal(hit.point.clone()), plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, hit.point), to: hit.point.clone(), from: hit.point.clone() };
      $("hint").classList.add("is-done");
    },
    { capture: true },
  );
  canvas.addEventListener("pointermove", (e) => {
    aim(e);
    if (grip) ray.ray.intersectPlane(grip.plane, grip.to);
    else canvas.style.cursor = ray.intersectObjects(me.meshes, false).length ? "pointer" : "";
  });
  for (const t of ["pointerup", "pointercancel"])
    canvas.addEventListener(t, () => {
      grip = null;
      controls.enabled = true;
    });
  function pull() {
    for (const m of [band, ...dots]) m.visible = !!grip;
    walker.pull = null;
    if (!grip) return;
    grip.mesh.updateMatrixWorld();
    grip.from.copy(grip.local).applyMatrix4(grip.mesh.matrixWorld);
    const d = grip.to.clone().sub(grip.from);
    const f = d.clone().multiplyScalar(45); // N per metre ...
    if (f.length() > 14) f.setLength(14); // ... up to 0.6 of its weight
    walker.pull = { body: grip.mesh.userData.body, f: f.toArray(), at: grip.from.toArray() };
    dots[0].position.copy(grip.from);
    dots[1].position.copy(grip.to);
    band.position.copy(grip.from).addScaledVector(d, 0.5);
    band.scale.set(1, 1, Math.max(1e-4, d.length()));
    band.lookAt(grip.to);
  }

  // ---------------------------------------------------------------- the loop
  controls.addEventListener("start", () => $("hint").classList.add("is-done"));
  const centre = new THREE.Vector3();
  const was = new THREE.Vector3(0, 0, 0.19);
  const mid = [0, 0];
  let owed = 0;
  let speed = 0;
  let shown = 0;
  stage.run((dt, now) => {
    steer(dt);
    pull();
    owed += dt;
    let n = 0;
    while (owed >= 0.01 && n++ < 6) {
      walker.step();
      owed -= 0.01;
    }
    if (n >= 6) owed = 0; // a slow machine slows down rather than falling behind
    if (walker.down > 1.6) {
      walker.reset();
      path.clear();
      mid.fill(0);
      was.set(camera.position.x - controls.target.x, camera.position.y - controls.target.y, 0);
      controls.target.set(0, 0, 0.19);
      camera.position.set(was.x, was.y, camera.position.z);
      was.set(0, 0, 0.19);
    }
    me.pose(walker.data);
    const q = walker.data.qpos;
    const v = walker.data.qvel;
    mid[0] += (q[0] - mid[0]) * Math.min(1, dt * 3); // the walk without its sway
    mid[1] += (q[1] - mid[1]) * Math.min(1, dt * 3);
    path.add(mid[0], mid[1]);

    // the camera walks along
    centre.set(q[0], q[1], 0.19);
    const k = Math.min(1, dt * 5);
    const dx = (centre.x - was.x) * k;
    const dy = (centre.y - was.y) * k;
    was.x += dx;
    was.y += dy;
    controls.target.x += dx;
    controls.target.y += dy;
    camera.position.x += dx;
    camera.position.y += dy;
    key.position.x += dx;
    key.position.y += dy;
    key.target.position.x += dx;
    key.target.position.y += dy;
    floor.position.x = Math.round(was.x / (2 * square)) * 2 * square;
    floor.position.y = Math.round(was.y / (2 * square)) * 2 * square;

    if (bump.material.opacity > 0) {
      bump.material.opacity = Math.max(0, bump.material.opacity - dt * 1.4);
      bump.scale.multiplyScalar(1 + dt * 3.2);
    }
    floor.material.color.lerp(ICE[slick ? 1 : 0], Math.min(1, dt * 5));
    floor.material.roughness += ((slick ? 0.62 : 0.86) - floor.material.roughness) * Math.min(1, dt * 5);
    speed += (Math.hypot(v[0], v[1]) - speed) * Math.min(1, dt * 1.6);
    if (now - shown > 0.25) {
      shown = now;
      $("speed").textContent = walker.down ? "The robot has fallen and will start again" : `${(speed * 100).toFixed(0)} cm/s${mine ? "" : ", steered automatically"}`;
    }
  });
}

// ================================================================ act two: one policy, three commands
function replay(meta, xml, bin, mujoco, geometry) {
  const box = $("walks");
  const model = mujoco.MjModel.from_xml_string(xml);
  const data = new mujoco.MjData(model);
  // from behind the start, so that left is left; from higher up on a narrow screen
  const narrow = box.clientWidth / box.clientHeight < 1.4;
  const view = narrow ? { position: [-2.9, 0.05, 1.95], target: [0.3, 0.05, 0.04], fov: 47, aspect: 0.9 } : { position: [-2.3, -0.3, 1.2], target: [0.4, 0.06, 0.09], fov: 25, aspect: 2.2 };
  const stage = createStage(box, { ...view, shadow: 2.0, distance: [1, 6], light: [-0.9, -1.3, 2.2] });
  const { scene } = stage;
  stage.floor({ square: 0.25, radius: 4.2, centre: [0.4, 0] });
  const bodies = [...new DOMParser().parseFromString(xml, "text/xml").querySelectorAll("worldbody body")].map((b) => b.getAttribute("name"));
  const order = [...new DOMParser().parseFromString(xml, "text/xml").querySelectorAll("worldbody joint")].map((j) => j.getAttribute("name"));

  // the lanes, and the path each command asks for at 0.15 m/s
  const SPEED = 0.15;
  const lane = narrow ? 0.27 : 0.36;
  const runs = { left: { y: lane, turn: 0.4 }, ahead: { y: 0, turn: 0 }, right: { y: -lane, turn: -0.4 } };
  for (const [k, r] of Object.entries(runs)) {
    const { n, at, hz } = meta.runs[k];
    r.n = n;
    r.rec = new Float32Array(bin, at, 19 * n);
    r.mid = (i) => {
      // the walk without its sway: the mean over one gait cycle (1 s)
      const w = Math.min(25, i, n - 1 - i);
      let x = 0;
      let y = 0;
      for (let j = i - w; j <= i + w; j++) (x += r.rec[19 * j]), (y += r.rec[19 * j + 1]);
      return [x / (2 * w + 1), y / (2 * w + 1) + r.y];
    };
    r.bot = robot(scene, geometry, bodies, BLUE);
    r.trace = trace(scene, BLUE);
    const asked = Array.from({ length: 121 }, (_, i) => {
      const t = (i / 120) * (n / hz);
      const a = r.turn * t;
      return r.turn ? new THREE.Vector3((SPEED / r.turn) * Math.sin(a), r.y + (SPEED / r.turn) * (1 - Math.cos(a)), 0.001) : new THREE.Vector3(SPEED * t, r.y, 0.001);
    });
    const guide = new THREE.Line(new THREE.BufferGeometry().setFromPoints(asked), new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.035, gapSize: 0.035, transparent: true, opacity: 0.6 }));
    guide.computeLineDistances();
    scene.add(guide);
  }
  function show(r, x) {
    const i = Math.min(r.n - 2, Math.floor(x));
    const t = Math.min(1, x - i);
    const a = r.rec.subarray(19 * i, 19 * i + 19);
    const b = r.rec.subarray(19 * i + 19, 19 * i + 38);
    const q = data.qpos;
    const mix = (j) => a[j] + (b[j] - a[j]) * t;
    for (let j = 0; j < 3; j++) q[j] = mix(j);
    const s = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6] < 0 ? -1 : 1;
    const w = [3, 4, 5, 6].map((j) => a[j] + (s * b[j] - a[j]) * t);
    const len = Math.hypot(...w);
    w.forEach((v, j) => (q[3 + j] = v / len));
    meta.joints.forEach((n, j) => (q[7 + order.indexOf(n)] = meta.home[j]));
    meta.legs.forEach((n, j) => (q[7 + order.indexOf(n)] = mix(7 + j)));
    mujoco.mj_kinematics(model, data);
    r.bot.pose(data, 0, r.y);
  }
  const bar = $("walks-time");
  let t = 0;
  let drawn = -1;
  let hold = 0;
  let playing = !reduced;
  const all = Object.values(runs);
  const N = runs.ahead.n - 1;
  bar.max = N;
  bar.addEventListener("input", () => {
    t = +bar.value;
    playing = false;
  });
  bar.addEventListener("change", () => (playing = !reduced));
  stage.run((dt) => {
    if (playing) {
      if (t >= N) {
        hold += dt;
        if (hold > 2.2) t = hold = 0;
      } else t = Math.min(N, t + dt * 50); // real time
      bar.value = t;
    }
    bar.style.setProperty("--at", `${(100 * t) / N}%`);
    if (t < drawn) {
      drawn = -1;
      for (const r of all) r.trace.clear();
    }
    for (const r of all) for (let i = drawn + 1; i <= t; i += 4) r.trace.add(...r.mid(i), 0.008);
    drawn = Math.floor(t);
    for (const r of all) show(r, t);
    $("walks-s").textContent = `${Math.round(t / 50)} s`;
  });
}
