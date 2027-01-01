"""Task plan: box path -> palm targets -> joint trajectories (IK), all arm IK in the torso frame.

Output (sampled every PLAN_DT): t, q (11 joints, config.ACTUATED order), qd, squeeze (N per palm),
carry (fraction of the box weight per hand), phase. `python trajectory.py` saves it to plan.csv.
"""
import numpy as np
import mujoco
import config as C
from kinematics import ArmKinematics

SIDES = (("right", -1), ("left", +1))


def smooth(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def palm_targets(r, z, gap):
    out = {}
    for side, sgn in SIDES:
        p = np.array([r + C.GRIP_X_OFFSET, sgn * (C.BOX_HALF + gap), z])
        out[side] = (p, np.array([0.0, -sgn, 0.0]))
    return out


def plan(model):
    K = ArmKinematics(model)
    seed = {"right": np.array([0.3, 0.3, 0.0, 1.2, 0.0]), "left": np.array([0.3, 0.3, 0.0, 1.2, 0.0])}
    worst = [0.0, 0.0]

    def ik(targets, q_seed):
        q = {}
        for side, _ in SIDES:
            best = None
            seeds = [q_seed[side]] if q_seed is not None else \
                [np.array(s) * (1 if side == "left" else 1) for s in
                 ([0, 0, 0, 0, 0], [0.5, 0.3, 0, 1.0, 0], [-0.5, 0.3, 0, 1.0, 0], [0.5, -0.3, 0, 1.5, 0.5],
                  [-0.5, -0.3, 0.5, 1.5, -0.5], [1.0, 0.5, -0.5, 1.0, 0], [-1.0, -0.5, 0.5, -1.0, 0])]
            for s0 in seeds:
                sol = K.solve_arm_ik(side, *targets[side], s0, 0.0)
                if best is None or sol[1] + 0.1 * sol[2] < best[1] + 0.1 * best[2]:
                    best = sol
            q[side] = best[0]
            worst[0] = max(worst[0], best[1]); worst[1] = max(worst[1], best[2])
        return q

    r0, z0 = C.BOX_RADIUS, C.BOX_Z_TABLE
    rp, rl = C.READY_PALM[0], C.READY_PALM[1]
    ready_t = {s: (np.array([rp, sg * rl, C.READY_PALM[2]]), np.array([0.0, -sg, 0.0])) for s, sg in SIDES}
    q_pre = ik(palm_targets(r0, z0, C.PREGRASP_GAP), None)
    q_ready = ik(ready_t, q_pre)
    q_home = q_ready if C.START_POSE is None else {s: np.array(v) for s, v in C.START_POSE.items()}

    def cart_seq(gap_a, gap_b, n, q_start):
        out, q = [], q_start
        for i in range(n + 1):
            s = smooth(i / n)
            q = ik(palm_targets(r0, z0, gap_a + (gap_b - gap_a) * s), q)
            out.append(q)
        return out

    press = -C.PRESS_DEPTH
    N = {name: int(round(dur / C.PLAN_DT)) for name, dur in C.PHASES}
    close = cart_seq(C.PREGRASP_GAP, press, N["close"], q_pre)
    q_grip = close[-1]

    # level carry: keep palm normal + forearm axis, palm y; x follows
    ref = {}
    for side, _ in SIDES:
        K._update(0.0, side, q_grip[side])
        p, n = K.palm(side)
        ref[side] = (p[1], p[2], n, K.forearm_axis(side))
    z_grip = ref["right"][1]

    def level(z_from, z_to, n):
        out, q, xs = [], {k: v.copy() for k, v in q_grip.items()}, []
        for i in range(n + 1):
            z = z_from + (z_to - z_from) * smooth(i / n)
            qi = {}
            for side, _ in SIDES:
                y_t, _, n_t, a_t = ref[side]
                qi[side], x, res = K.solve_level_ik(side, y_t, z, n_t, a_t, q[side])
                worst[0] = max(worst[0], res)
                xs.append(x)
            q = qi
            out.append(qi)
        return out, xs

    lift, x_lift = level(z_grip, z_grip + C.LIFT, N["lift"])
    lower, _ = level(z_grip + C.LIFT, z_grip - C.PLACE_PRESS, N["lower"])
    print(f"level carry: palm x {x_lift[0]:.3f} -> {x_lift[-1]:.3f} m for {C.LIFT * 100:.0f} cm lift")
    q_rel = lower[-1]
    open_t = {}
    for side, sg in SIDES:
        K._update(0.0, side, q_rel[side])
        p, n = K.palm(side)
        open_t[side] = (p - n * (C.PREGRASP_GAP - press), n)
    q_open = ik(open_t, q_rel)
    opening = []
    for i in range(N["open"] + 1):
        s = smooth(i / N["open"])
        tg = {side: ((1 - s) * K.fk(side, q_rel[side])[0] + s * open_t[side][0], open_t[side][1])
              for side, _ in SIDES}
        opening.append(ik(tg, opening[-1] if opening else q_rel))

    turn = C.PLACE_ANGLE
    S = C.SQUEEZE

    def joint(qa, qb):
        return lambda s: {k: qa[k] + (qb[k] - qa[k]) * s for k in qa}

    def seq(lst):
        return lambda s, tau: lst[int(round(tau * (len(lst) - 1)))]

    # phase: (arms(s, tau), waist(s), squeeze(s), carry(s)); seq() phases are already time-scaled
    phases = {
        "settle":   (lambda s, t: q_home,               lambda s: 0.0,         lambda s: 0,           lambda s: 0),
        "approach": (lambda s, t: joint(q_home, q_pre)(s), lambda s: 0.0,      lambda s: 0,           lambda s: 0),
        "close":    (seq(close),                         lambda s: 0.0,         lambda s: 0,           lambda s: 0),
        "squeeze":  (lambda s, t: q_grip,                lambda s: 0.0,         lambda s: S * s,       lambda s: np.clip((s - 0.5) / 0.5, 0, 1)),
        "lift":     (seq(lift),                          lambda s: 0.0,         lambda s: S,           lambda s: 1),
        "turn":     (lambda s, t: lift[-1],              lambda s: turn * s,    lambda s: S,           lambda s: 1),
        "lower":    (seq(lower),                         lambda s: turn,        lambda s: S,           lambda s: 1),
        "release":  (lambda s, t: q_rel,                 lambda s: turn,        lambda s: S * (1 - s), lambda s: np.clip(1 - 2 * s, 0, 1)),
        "open":     (seq(opening),                       lambda s: turn,        lambda s: 0,           lambda s: 0),
        "withdraw": (lambda s, t: joint(opening[-1], q_home)(s), lambda s: turn, lambda s: 0,          lambda s: 0),
    }
    t_all, q_all, sq_all, ca_all, ph_all = [], [], [], [], []
    t0 = 0.0
    for name, dur in C.PHASES:
        n = N[name]
        arms, waist, sq, ca = phases[name]
        for i in range(n):
            tau = i / n
            s = smooth(tau)
            qa = arms(s, tau)
            t_all.append(t0 + i * C.PLAN_DT)
            q_all.append(np.concatenate([[waist(s)], qa["right"], qa["left"]]))
            sq_all.append(sq(s)); ca_all.append(ca(s)); ph_all.append(name)
        t0 += n * C.PLAN_DT
    t_all.append(t0); q_all.append(q_all[-1]); sq_all.append(0); ca_all.append(0); ph_all.append("end")
    t = np.array(t_all); q = np.array(q_all)
    qd = np.gradient(q, t, axis=0)
    print(f"plan: {t[-1]:.1f} s, worst IK error {worst[0] * 1000:.3f} mm / normal {worst[1]:.5f}")
    return dict(t=t, q=q, qd=qd, squeeze=np.array(sq_all), carry=np.array(ca_all),
                phase=np.array(ph_all), q0=q[0])


def save_csv(p, path="plan.csv"):
    header = "t,phase,squeeze_N,carry," + ",".join(C.ACTUATED)
    with open(path, "w") as f:
        f.write(header + "\n")
        for i in range(len(p["t"])):
            f.write(f"{p['t'][i]:.3f},{p['phase'][i]},{p['squeeze'][i]:.2f},{p['carry'][i]:.3f}," +
                    ",".join(f"{v:.6f}" for v in p["q"][i]) + "\n")


if __name__ == "__main__":
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    p = plan(m)
    save_csv(p)
    np.set_printoptions(precision=3, suppress=True)
    for name in ("settle", "approach", "close", "squeeze", "lift", "turn", "lower", "open", "withdraw"):
        i = np.where(p["phase"] == name)[0][0]
        print(name, p["q"][i])
