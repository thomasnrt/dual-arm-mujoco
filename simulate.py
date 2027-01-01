"""Run the full task in MuJoCo with physics, log everything and render the video.

    python simulate.py            # simulate + video (results/)
    python simulate.py --view     # watch it live in the MuJoCo viewer instead

Control law for the 11 motors (computed every physics step):

    tau = Kp (q_des - q) + Kd (qd_des - qd)     PD tracking of the planned joints
        + g(q) + c(q, qd)                       gravity + Coriolis of the robot (qfrc_bias)
        + sum_hands J_palm^T F_hand             feed-forward for the box (statics: tau = J^T F)

with F_hand = squeeze * n_palm + carry * (m g / 2) * z   (force the palm applies on the box)
and tau clipped to the motor torque limits. The box is held ONLY by friction.
"""
import os, sys, time
import numpy as np
import mujoco
import config as C
from trajectory import plan, save_csv

OUT = "results"


def gains(name):
    for key in ("waist", "shoulder", "elbow", "wrist"):
        if key in name:
            return C.KP[key], C.KD[key]
    raise ValueError(name)


class Controller:
    def __init__(self, m, p):
        self.m, self.p = m, p
        self.jid = [m.joint(j).id for j in C.ACTUATED]
        self.qadr = m.jnt_qposadr[self.jid]
        self.dadr = m.jnt_dofadr[self.jid]
        self.act = [m.actuator(f"{j}_motor").id for j in C.ACTUATED]
        self.lim = m.actuator_ctrlrange[self.act, 1]
        g = np.array([gains(j) for j in C.ACTUATED])
        self.kp, self.kd = g[:, 0], g[:, 1]
        self.palm_site = {s: m.site(f"{s}_palm").id for s in ("right", "left")}
        self.wrist = {s: m.body(f"{s}_wrist_link").id for s in ("right", "left")}
        self.jac = np.zeros((3, m.nv))

    def reference(self, t):
        p = self.p
        i = np.clip(np.searchsorted(p["t"], t) - 1, 0, len(p["t"]) - 2)
        a = (t - p["t"][i]) / (p["t"][i + 1] - p["t"][i])
        q = (1 - a) * p["q"][i] + a * p["q"][i + 1]
        qd = (1 - a) * p["qd"][i] + a * p["qd"][i + 1]
        return q, qd, p["squeeze"][i], p["carry"][i], p["phase"][i]

    def __call__(self, d):
        q_des, qd_des, squeeze, carry, phase = self.reference(d.time)
        q, qd = d.qpos[self.qadr], d.qvel[self.dadr]
        tau_pd = self.kp * (q_des - q) + self.kd * (qd_des - qd)
        tau_bias = d.qfrc_bias[self.dadr].copy()          # robot gravity + Coriolis
        tau_ff = np.zeros(len(self.act))
        for side in ("right", "left"):
            n = d.xmat[self.wrist[side]].reshape(3, 3) @ C.PAD_NORMAL_LOCAL[side]
            F = squeeze * n + carry * (C.BOX_MASS * C.G / 2) * np.array([0, 0, 1.0])
            mujoco.mj_jacSite(self.m, d, self.jac, None, self.palm_site[side])
            tau_ff += self.jac[:, self.dadr].T @ F
        tau = tau_pd + tau_bias + tau_ff
        tau_cmd = np.clip(tau, -self.lim, self.lim)
        d.ctrl[self.act] = tau_cmd
        return dict(q_des=q_des, tau=tau_cmd, tau_unclipped=tau, tau_ff=tau_ff,
                    tau_bias=tau_bias, squeeze=squeeze, carry=carry, phase=phase)


def pad_forces(m, d, box_gid, pad_gid):
    """Total normal and tangential contact force between each pad and the box (N)."""
    out = {}
    f6 = np.zeros(6)
    for side, gid in pad_gid.items():
        fn, ft = 0.0, np.zeros(2)
        for k in range(d.ncon):
            c = d.contact[k]
            if {c.geom1, c.geom2} == {box_gid, gid}:
                mujoco.mj_contactForce(m, d, k, f6)
                fn += f6[0]; ft += f6[1:3]
        out[side] = (fn, np.linalg.norm(ft))
    return out


def simulate(render=True):
    os.makedirs(OUT, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    p = plan(m)
    save_csv(p, os.path.join(OUT, "plan.csv"))
    ctrl = Controller(m, p)
    d.qpos[ctrl.qadr] = p["q0"]
    mujoco.mj_forward(m, d)

    box_bid = m.body("box").id
    box_gid = m.geom("box_geom").id
    pad_gid = {s: m.geom(f"{s}_pad").id for s in ("right", "left")}
    palm_sid = {s: m.site(f"{s}_palm").id for s in ("right", "left")}

    if render:
        import imageio.v2 as iio
        W, H = C.VIDEO_SIZE
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        renderer = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.05, 0.10, 0.80]
        cam.distance, cam.azimuth, cam.elevation = 2.3, -145, -28
        writer = iio.get_writer(os.path.join(OUT, "task.mp4"), fps=C.VIDEO_FPS,
                                codec="libx264", quality=8, macro_block_size=1)
        frame_every = int(round(1 / (C.VIDEO_FPS * C.SIM_DT)))
        overlay = Overlay(W)

    log = {k: [] for k in ("t", "q", "q_des", "tau", "tau_unclipped", "tau_ff", "tau_bias",
                           "squeeze_des", "fn_r", "fn_l", "ft_r", "ft_l", "box_pos",
                           "box_quat", "palm_r", "palm_l", "phase")}
    log_every = int(round(C.PLAN_DT / C.SIM_DT))
    T = p["t"][-1] + 1.0                     # 1 s extra at the end to check the box stays put
    n_steps = int(T / C.SIM_DT)
    t_wall = time.time()
    for step in range(n_steps):
        info = ctrl(d)
        mujoco.mj_step(m, d)

        if step % log_every == 0:
            f = pad_forces(m, d, box_gid, pad_gid)
            log["t"].append(d.time)
            log["q"].append(d.qpos[ctrl.qadr].copy())
            for k in ("q_des", "tau", "tau_unclipped", "tau_ff", "tau_bias"):
                log[k].append(info[k])
            log["squeeze_des"].append(info["squeeze"])
            log["fn_r"].append(f["right"][0]); log["ft_r"].append(f["right"][1])
            log["fn_l"].append(f["left"][0]); log["ft_l"].append(f["left"][1])
            log["box_pos"].append(d.xpos[box_bid].copy())
            log["box_quat"].append(d.xquat[box_bid].copy())
            log["palm_r"].append(d.site_xpos[palm_sid["right"]].copy())
            log["palm_l"].append(d.site_xpos[palm_sid["left"]].copy())
            log["phase"].append(info["phase"])

        if render and step % frame_every == 0:
            renderer.update_scene(d, cam)
            img = renderer.render()
            writer.append_data(overlay(img, d.time, info["phase"],
                                       pad_forces(m, d, box_gid, pad_gid)))

    if render:
        writer.close()
    log = {k: np.array(v) for k, v in log.items()}
    np.savez(os.path.join(OUT, "log.npz"), **log)
    print(f"simulated {T:.1f} s in {time.time() - t_wall:.1f} s wall time -> {OUT}/")
    return log


class Overlay:
    """Writes time, phase and palm forces on each video frame."""
    def __init__(self, W):
        from PIL import ImageFont
        try:
            self.font = ImageFont.truetype("DejaVuSans.ttf", 26)
        except OSError:
            self.font = ImageFont.load_default()

    def __call__(self, img, t, phase, forces):
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        txt = (f"t = {t:5.2f} s   phase: {phase}\n"
               f"palm normal force  R {forces['right'][0]:5.1f} N   L {forces['left'][0]:5.1f} N"
               f"   (min {C.N_MIN:.0f} N)")
        dr.multiline_text((24, 18), txt, fill=(255, 255, 255), font=self.font, spacing=8)
        return np.asarray(im)


def view():
    """Live view in the interactive MuJoCo viewer (needs a screen)."""
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    ctrl = Controller(m, plan(m))
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running() and d.time < ctrl.p["t"][-1] + 1.0:
            t0 = time.time()
            ctrl(d)
            mujoco.mj_step(m, d)
            v.sync()
            time.sleep(max(0.0, C.SIM_DT - (time.time() - t0)))   # real time


if __name__ == "__main__":
    if "--view" in sys.argv:
        view()
    else:
        simulate(render="--no-video" not in sys.argv)
