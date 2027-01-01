"""Run the task and save 4 still frames (grasp, lift, turn, placed) + robot-table contact check."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
import config as C
from trajectory import plan
from simulate import Controller

m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
d = mujoco.MjData(m)
p = plan(m)
ctrl = Controller(m, p)
d.qpos[ctrl.qadr] = p["q0"]
mujoco.mj_forward(m, d)

ends = np.cumsum([dur for _, dur in C.PHASES])
names = [n for n, _ in C.PHASES]
shots = {"grasp": ends[names.index("squeeze")], "lift": ends[names.index("lift")],
         "turn": ends[names.index("turn")], "placed": p["t"][-1] + 1.0}
W, H = 1200, 1050
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
ren = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0.24, 0.16, 0.80]
cam.distance, cam.azimuth, cam.elevation = 1.55, -140, -24
opt = mujoco.MjvOption()
table_bodies = {m.body("table_a").id, m.body("table_b").id}
robot_geoms = {g for g in range(m.ngeom) if m.geom_contype[g] == 2}
hits, tilt = 0, 0.0
taken = set()
os.makedirs("results/frames", exist_ok=True)
for step in range(int((p["t"][-1] + 1.0) / C.SIM_DT) + 1):
    ctrl(d)
    mujoco.mj_step(m, d)
    for k in range(d.ncon):
        c = d.contact[k]
        g = {c.geom1, c.geom2}
        if g & robot_geoms and {m.geom_bodyid[x] for x in g} & table_bodies:
            hits += 1
    zz = d.xmat[m.body("box").id].reshape(3, 3)[2, 2]
    if 4.0 < d.time < 13.0:
        tilt = max(tilt, np.degrees(np.arccos(np.clip(zz, -1, 1))))
    for name, ts in shots.items():
        if name not in taken and d.time >= ts - 1e-9 - 2 * C.SIM_DT:
            ren.update_scene(d, cam, opt)
            import imageio.v2 as iio
            iio.imwrite(f"results/frames/{name}.png", ren.render())
            taken.add(name)
print("robot-table contacts:", hits, " max box tilt while held (deg): %.2f" % tilt, "frames:", sorted(taken))
