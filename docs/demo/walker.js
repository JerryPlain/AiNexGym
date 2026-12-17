// The released v2 policy walking in MuJoCo, in the browser: the control loop of
// src/ainexgym/env.py (100 Hz policy, 200 Hz physics, PD torques on the legs)
// on the robot written by scripts/export_web_demo.py, whose --check runs the
// same loop in Python.

const DT = 0.01;
const KP = 30;
const KD = 1;
const TORQUE = 4; // N m
const SCALE = 0.25; // rad per unit of action
const CLIP = 4;
const SWING = 0.3; // rad, the gait reference
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function half(buffer, at, n) {
  const h = new Uint16Array(buffer, at, n);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const e = (h[i] >> 10) & 31;
    const f = h[i] & 1023;
    out[i] = (h[i] >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
  }
  return out;
}

/** The actor: three hidden layers with ELU, 305 numbers in, 12 joint targets out. */
export class Policy {
  constructor(buffer, layers) {
    this.layers = layers.map(({ shape: [m, n], w, b }) => ({ m, n, W: half(buffer, w, m * n), b: new Float32Array(buffer, b, m), out: new Float32Array(m) }));
  }
  run(x) {
    this.layers.forEach(({ m, n, W, b, out }, l) => {
      const last = l === this.layers.length - 1;
      for (let i = 0, k = 0; i < m; i++) {
        let s = b[i];
        for (let j = 0; j < n; j++, k++) s += W[k] * x[j];
        out[i] = last || s > 0 ? s : Math.exp(s) - 1;
      }
      x = out;
    });
    return x;
  }
}

/** Joint and body order as MuJoCo compiles them: the order they appear in the file. */
export function outline(xml) {
  const doc = new DOMParser().parseFromString(xml, "text/xml");
  return {
    joints: [...doc.querySelectorAll("worldbody joint")].map((j) => j.getAttribute("name")),
    bodies: [...doc.querySelectorAll("worldbody body")].map((b) => b.getAttribute("name")),
    motors: [...doc.querySelectorAll("actuator > *")].map((a) => a.getAttribute("joint")),
  };
}

export class Walker {
  constructor(mujoco, xml, meta, policy) {
    this.mj = mujoco;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
    this.policy = policy;
    this.meta = meta;
    const { joints, bodies, motors } = outline(xml);
    this.bodies = bodies; // body i + 1 in MuJoCo, after the world
    this.at = Object.fromEntries(joints.map((n, i) => [n, i]));
    this.legs = meta.legs.map((n) => this.at[n]);
    this.holds = motors.slice(12).map((n) => meta.home.v2[meta.joints.indexOf(n)]);
    this.q0 = Float64Array.from(meta.stance);
    this.command = [0, 0, 0]; // forward m/s, sideways m/s, turn rad/s
    this.hold = true; // keep the heading while no turn is asked for
    this.heading = 0;
    this.pull = null; // { body, f: [x, y, z], at: [x, y, z] } a hand on the robot
    this.obs = new Float32Array(305);
    this.reset();
  }

  reset() {
    const { mj, model, data, meta } = this;
    mj.mj_resetData(model, data);
    const q = data.qpos;
    meta.joints.forEach((n, i) => (q[7 + this.at[n]] = meta.home.v2[i]));
    q[2] = 0.228;
    const u = data.ctrl;
    this.holds.forEach((v, i) => (u[12 + i] = v));
    this.obs.fill(0);
    this.k = 0;
    this.yaw = 0;
    this.heading = 0;
    this.down = 0; // seconds since it fell
    mj.mj_forward(model, data);
  }

  set friction(f) {
    const g = this.model.geom_friction;
    for (let i = 0; i < g.length; i += 3) g[i] = f;
  }

  /** An instant change of the torso's velocity, as the pushes in training. */
  shove(vx, vy) {
    const v = this.data.qvel;
    v[0] += vx;
    v[1] += vy;
  }

  /** One 10 ms control step. */
  step() {
    const { mj, model, data, legs, q0, obs } = this;
    const a = this.policy.run(obs);
    const act = new Float64Array(12);
    for (let i = 0; i < 12; i++) act[i] = clamp(a[i], -CLIP, CLIP);
    const x = data.xfrc_applied;
    x.fill(0);
    if (this.pull) {
      const { body, f, at } = this.pull;
      const c = data.xipos;
      const r = [at[0] - c[3 * body], at[1] - c[3 * body + 1], at[2] - c[3 * body + 2]];
      x.set([f[0], f[1], f[2], r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]], 6 * body);
    }
    for (let s = 0; s < 2; s++) {
      const q = data.qpos;
      const v = data.qvel;
      const u = data.ctrl;
      for (let i = 0; i < 12; i++) u[i] = clamp(KP * (act[i] * SCALE + q0[i] - q[7 + legs[i]]) - KD * v[6 + legs[i]], -TORQUE, TORQUE);
      mj.mj_step(model, data);
    }
    this.k++;
    this.observe(act);
  }

  observe(act) {
    const q = this.data.qpos;
    const v = this.data.qvel;
    const [w, x, y, z] = [q[3], q[4], q[5], q[6]];
    const gx = -2 * (x * z - w * y); // gravity in the torso's frame
    const gy = -2 * (y * z + w * x);
    const gz = -(1 - 2 * (x * x + y * y));
    this.yaw = Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z));
    if (q[2] < 0.15 || gz > -0.7) this.down += DT;

    let [vx, vy, wz] = this.command;
    if (wz !== 0 || !this.hold) this.heading = this.yaw;
    else if (vx || vy) {
      const e = this.heading - this.yaw;
      wz = clamp(0.5 * Math.atan2(Math.sin(e), Math.cos(e)), -0.5, 0.5);
    }
    const t = this.k * DT;
    const sn = Math.sin(2 * Math.PI * t);
    const still = Math.hypot(vx, vy, wz) < 1e-6;
    const both = still || Math.abs(sn) < 0.1; // both feet down
    const l = both ? 0 : Math.min(sn, 0) * SWING;
    const r = both ? 0 : Math.max(sn, 0) * SWING;
    const ref = [0, 0, 1.5 * l, -l, 0.5 * l, 0, 0, 0, 1.5 * r, -r, 0.5 * r, 0];

    const o = new Float32Array(61);
    o.set([sn, Math.cos(2 * Math.PI * t), 2 * vx, 2 * vy, 0.25 * wz, 0.25 * v[3], 0.25 * v[4], 0.25 * v[5], gx, gy, gz]);
    for (let i = 0; i < 12; i++) {
      const j = this.legs[i];
      const e = q[7 + j] - this.q0[i];
      o[11 + i] = e;
      o[23 + i] = 0.05 * v[6 + j];
      o[35 + i] = e - ref[i];
      o[49 + i] = act[i];
    }
    o[47] = both || sn >= 0 ? 1 : 0;
    o[48] = both || sn < 0 ? 1 : 0;
    if (this.k === 1) for (let i = 0; i < 5; i++) this.obs.set(o, 61 * i);
    else {
      this.obs.copyWithin(0, 61);
      this.obs.set(o, 244);
    }
  }
}
