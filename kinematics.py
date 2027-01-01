"""Palm kinematics and IK for the 5-DOF arms.

The IK solves for palm position (3) and palm normal (2) with bounded least squares on MuJoCo's
Jacobian. The rotation of the palm about its normal is left free, which a flat squeeze grasp allows.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares
import config as C


class ArmKinematics:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)          # private data: does not disturb the simulation
        self.ids = {s: [model.joint(j).id for j in C.ARM_JOINTS[s]] for s in ("right", "left")}
        self.qadr = {s: model.jnt_qposadr[self.ids[s]] for s in self.ids}
        self.dadr = {s: model.jnt_dofadr[self.ids[s]] for s in self.ids}
        self.lo = {s: model.jnt_range[self.ids[s], 0] for s in self.ids}
        self.hi = {s: model.jnt_range[self.ids[s], 1] for s in self.ids}
        self.site = {s: model.site(f"{s}_palm").id for s in self.ids}
        self.body = {s: model.body(f"{s}_wrist_link").id for s in self.ids}
        self.waist_adr = model.jnt_qposadr[model.joint(C.WAIST).id]
        self.w = 0.3        # weight of the normal error vs. position error (m per unit vector)

    # ------------------------------------------------------------ forward kinematics
    def _update(self, q_waist, side=None, q_arm=None):
        if side is not None:
            self.d.qpos[self.qadr[side]] = q_arm
        self.d.qpos[self.waist_adr] = q_waist
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)      # needed by the Jacobian functions

    def palm(self, side):
        """World position and outward normal of the palm (call after _update)."""
        p = self.d.site_xpos[self.site[side]].copy()
        R = self.d.xmat[self.body[side]].reshape(3, 3)
        n = R @ C.PAD_NORMAL_LOCAL[side]
        return p, n

    def fk(self, side, q_arm, q_waist=0.0):
        self._update(q_waist, side, q_arm)
        return self.palm(side)

    # ------------------------------------------------------------ inverse kinematics
    def solve_arm_ik(self, side, p_target, n_target, q_seed, q_waist):
        """Joint angles (5) that put the palm at p_target with normal n_target."""
        n_target = n_target / np.linalg.norm(n_target)

        def residual(q):
            self._update(q_waist, side, q)
            p, n = self.palm(side)
            return np.concatenate([p - p_target, self.w * (n - n_target)])

        def jacobian(q):
            self._update(q_waist, side, q)
            p, n = self.palm(side)
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, None, self.site[side])
            mujoco.mj_jacBody(self.m, self.d, None, jr, self.body[side])
            Jp = jp[:, self.dadr[side]]
            Jn = np.cross(jr[:, self.dadr[side]].T, n).T     # d n / d q = omega x n
            return np.vstack([Jp, self.w * Jn])

        q0 = np.clip(q_seed, self.lo[side] + 1e-6, self.hi[side] - 1e-6)
        sol = least_squares(residual, q0, jac=jacobian,
                            bounds=(self.lo[side], self.hi[side]),
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
        r = sol.fun
        return sol.x, np.linalg.norm(r[:3]), np.linalg.norm(r[3:]) / self.w

    def forearm_axis(self, side):
        """Direction of the forearm (wrist link x axis) in the world (call after _update)."""
        return self.d.xmat[self.body[side]].reshape(3, 3)[:, 0].copy()

    def solve_level_ik(self, side, y_t, z_t, n_t, a_t, q_seed):
        """IK that keeps the box LEVEL while carrying it (torso frame, waist = 0).

        With the box held, the pads must keep (1) their normal n_t and (2) their
        rotation about that normal (forearm axis a_t), otherwise the box tilts with
        the pads. Together with the palm's sideways position y_t and height z_t that
        is again 5 constraints for 5 joints - so the forward distance x is NOT free:
        it comes out of the solution. Returns (q, palm_x, residual)."""
        def residual(q):
            self._update(0.0, side, q)
            p, n = self.palm(side)
            a = self.forearm_axis(side)
            return np.concatenate([[p[1] - y_t, p[2] - z_t], self.w * (n - n_t), self.w * (a - a_t)])

        q0 = np.clip(q_seed, self.lo[side] + 1e-6, self.hi[side] - 1e-6)
        sol = least_squares(residual, q0, bounds=(self.lo[side], self.hi[side]),
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        self._update(0.0, side, sol.x)
        return sol.x, self.palm(side)[0][0], np.linalg.norm(sol.fun)
