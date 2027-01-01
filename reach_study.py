"""Where should the box be? Grasp IK + level lift + static torques + clearance over a grid.

python reach_study.py   ->  results/reach_study.csv and the best (radius, height)
"""
import itertools, os
import numpy as np
import mujoco
import config as C
from kinematics import ArmKinematics

SIDES = (("right", -1), ("left", 1))


def model_with_box():
    xml = open(C.ROBOT_XML).read().replace(
        "</worldbody>",
        f'<body name="box" mocap="true"><geom name="box_geom" type="box" size="{C.BOX_HALF} {C.BOX_HALF} {C.BOX_HALF}" '
        f'contype="1" conaffinity="3"/></body></worldbody>', 1)
    cwd = os.getcwd(); os.chdir(os.path.dirname(C.ROBOT_XML))
    m = mujoco.MjModel.from_xml_string(xml); os.chdir(cwd)
    return m


def evaluate(m, K, d, r, z):
    out = dict(r=r, z=z, ok=False)
    box = m.geom("box_geom").id
    skip = {m.geom(f"{s}_{g}").id for s, _ in SIDES for g in ("palm_geom", "pad")}
    robot_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] == 2 and g not in skip]
    q, worst_tau, worst_ratio, ref = {}, 0.0, 0.0, {}
    kinds = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist"]
    lim = np.array([C.JOINT_TORQUE.get(k, C.MOTOR_TORQUE["arm"]) for k in kinds])
    for zz, tag in ((z, "grasp"), (z + C.LIFT, "lift")):
        for side, sgn in SIDES:
            if tag == "lift":
                y_t, n_t, a_t = ref[side]
                q[side], x, res = K.solve_level_ik(side, y_t, zz, n_t, a_t, q[side])
                if res > 1e-3:
                    out["fail"] = f"lift IK {side}"
                    return out
                out["r_lift"] = x
                continue
            p = np.array([r + C.GRIP_X_OFFSET, sgn * (C.BOX_HALF - C.PRESS_DEPTH), zz])
            n = np.array([0, -sgn, 0.0])
            best = None
            seeds = [q.get(side)] if tag == "lift" else [np.array(s) * (1 if side == "left" else 1)
                                                         for s in itertools.product((-0.6, 0.3, 0.9), (-0.3, 0.2), (-0.5, 0.5), (0.0, 1.0), (0.0,))]
            for s0 in seeds:
                qs, ep, en = K.solve_arm_ik(side, p, n, s0, 0.0)
                if best is None or ep + 0.1 * en < best[1] + 0.1 * best[2]:
                    best = (qs, ep, en)
            if best[1] > 1e-3 or best[2] > 1e-3:
                out["fail"] = f"{tag} IK {side}"
                return out
            q[side] = best[0]
            K._update(0.0, side, q[side])
            ref[side] = (p[1], K.palm(side)[1], K.forearm_axis(side))
        d.qpos[:] = 0
        for side, _ in SIDES:
            d.qpos[K.qadr[side]] = q[side]
        d.mocap_pos[0] = [out.get("r_lift", r) if tag == "lift" else r, 0, zz]
        mujoco.mj_forward(m, d)
        for side, sgn in SIDES:
            jac = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jac, None, K.site[side])
            F = C.SQUEEZE * np.array([0, -sgn, 0]) + (C.BOX_MASS * C.G / 2) * np.array([0, 0, 1])
            tau = d.qfrc_bias[K.dadr[side]] + jac[:, K.dadr[side]].T @ F
            worst_tau = max(worst_tau, np.abs(tau).max()); worst_ratio = max(worst_ratio, (np.abs(tau) / lim).max())
        ft = np.zeros(6)
        clear = min(mujoco.mj_geomDistance(m, d, g, box, 0.3, ft) for g in robot_geoms)
        out[f"clear_{tag}"] = clear
    out.update(ok=True, tau_max=worst_tau, ratio=worst_ratio, q_left=np.round(q["left"], 3).tolist())
    return out


def main():
    m = model_with_box(); d = mujoco.MjData(m); K = ArmKinematics(m)
    rows = []
    for r in np.arange(0.30, 0.53, 0.02):
        for z in np.arange(0.60, 0.95, 0.03):
            rows.append(evaluate(m, K, d, round(r, 3), round(z, 3)))
    good = [x for x in rows if x["ok"] and min(x["clear_grasp"], x["clear_lift"]) > 0.005 and x["ratio"] < 1]
    os.makedirs("results", exist_ok=True)
    with open("results/reach_study.csv", "w") as f:
        f.write("radius_m,height_m,feasible,max_torque_Nm,torque_ratio,clearance_m\n")
        for x in rows:
            f.write(f"{x['r']},{x['z']},{int(x['ok'])},{x.get('tau_max', '')},{x.get('ratio', '')},"
                    f"{min(x.get('clear_grasp', 0), x.get('clear_lift', 0)) if x['ok'] else ''}\n")
    print(f"{len(good)} / {len(rows)} positions feasible, clear and within the motor torque")
    for x in sorted(good, key=lambda x: x["ratio"])[:8]:
        print(f"  r {x['r']:.2f}  z {x['z']:.2f}  peak {x['tau_max']:5.1f} N m ({100 * x['ratio']:.0f} %)  "
              f"clearance {100 * min(x['clear_grasp'], x['clear_lift']):.1f} cm  q_left {x['q_left']}")


if __name__ == "__main__":
    main()
