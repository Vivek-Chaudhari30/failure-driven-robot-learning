"""Failure taxonomy F1-F8 over privileged signals (EXPERIMENT_DESIGN section 6).

Predicates run over a recorded episode. The primary label is the earliest-triggered OUTCOME
predicate (F1-F6), ties broken by the order F1..F6. F7 (unstable motion) is a motion-quality flag:
it is the primary label only when no outcome predicate fired, otherwise it stays in `flags`.
F7 uses action jerk and arm joint velocity; joint-limit contact is only recorded in `diag`.
F8 (timeout) is the label when nothing fired. All triggered flags and the failure timestep are kept.
This module labels *what happened* (detection). *Why* is the diagnosis module's job.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fdrl.config import FailureCfg, TaskCfg
from fdrl.sim.obs import tilt_from_quat_xyzw, wrap_sym90, yaw_from_quat_xyzw

CODES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
OUTCOME_CODES = ("F1", "F2", "F3", "F4", "F5", "F6")
N_ARM_JOINTS = 7  # Franka arm joints; joint_vel columns 7-8 are the fingers
NAMES = {
    "F1": "approach_failure",
    "F2": "misaligned_grasp",
    "F3": "missed_grasp",
    "F4": "slip",
    "F5": "drop",
    "F6": "disturbed_object",
    "F7": "unstable_motion",
    "F8": "timeout",
}


@dataclass
class FailureLabel:
    label: str | None  # primary code, None on success
    flags: list[str]  # all triggered codes (also recorded for successes, as near-miss info)
    t: int | None  # timestep of the primary failure
    diag: dict[str, float]


def _first(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Length of the current run of consecutive True values ending at each step."""
    out = np.zeros(mask.shape[0], dtype=np.int64)
    n = 0
    for i, m in enumerate(mask):
        n = n + 1 if m else 0
        out[i] = n
    return out


def label_episode(
    priv: dict[str, np.ndarray],
    actions: np.ndarray,
    success: bool,
    task: TaskCfg,
    cfg: FailureCfg,
) -> FailureLabel:
    L = actions.shape[0]
    T = task.horizon
    ee = priv["ee_pos"].astype(np.float64)
    cube = priv["cube_pos"].astype(np.float64)
    z0 = float(priv["cube_z0"][0])
    lr = priv["contact_lr"]
    both = lr.min(axis=1) > cfg.contact_force_eps
    anyc = lr.max(axis=1) > cfg.contact_force_eps
    width = priv["gripper_width"]
    ee_yaw = yaw_from_quat_xyzw(priv["ee_quat"])
    cube_yaw = yaw_from_quat_xyzw(priv["cube_quat"])
    yaw_err = np.abs(wrap_sym90(cube_yaw - ee_yaw))
    dxy = np.linalg.norm(cube[:, :2] - ee[:, :2], axis=1)
    dz = np.abs(cube[:, 2] - ee[:, 2])
    trig: dict[str, int] = {}

    # F1 approach failure
    t_lim = min(int(cfg.approach_frac_T * T), L)
    near = (dxy < cfg.approach_xy) & (dz < cfg.approach_z)
    if not near[:t_lim].any() and (not success):
        trig["F1"] = max(t_lim - 1, 0)

    # gripper close events near the cube
    g = actions[:, 6] < 0
    close_ev = g & np.concatenate([[True], ~g[:-1]])
    near_close = close_ev & (dxy < 0.05) & (dz < 0.05)
    t_close = _first(near_close)
    diag: dict[str, float] = {
        "min_ee_cube_dist": float(np.min(np.hypot(dxy, dz))),
        "grasp_yaw_err_deg": float("nan"),
        "grasp_xy_err": float("nan"),
        "grasp_z_err": float("nan"),
    }
    if t_close is not None:
        diag["grasp_yaw_err_deg"] = float(math.degrees(yaw_err[t_close]))
        diag["grasp_xy_err"] = float(dxy[t_close])
        diag["grasp_z_err"] = float(dz[t_close])
        if (
            yaw_err[t_close] > math.radians(cfg.misalign_yaw_deg)
            or dxy[t_close] > cfg.misalign_xy
            or dz[t_close] > cfg.misalign_z
        ):
            trig["F2"] = t_close

    # F3 missed grasp: fully closed with no finger contact
    t3 = _first((width < cfg.closed_width_eps) & ~anyc)
    if t3 is not None:
        trig["F3"] = t3

    # F4 slip: in contact, relative displacement grows before reaching success height
    t_grasp = _first(both)
    max_slip = 0.0
    if t_grasp is not None:
        rel = (cube - ee) - (cube[t_grasp] - ee[t_grasp])
        disp = np.linalg.norm(rel, axis=1)
        was_contact = both | np.concatenate([[False], both[:-1]])
        below = cube[:, 2] < z0 + task.success_height
        valid = was_contact & (np.arange(L) >= t_grasp)
        max_slip = float(np.max(np.where(valid, disp, 0.0)))
        t4 = _first(valid & below & (disp > cfg.slip_disp))
        if t4 is not None:
            trig["F4"] = t4
    diag["max_slip"] = max_slip

    # F5 drop: rose above z0 + drop_height, then lost contact and fell
    height = cube[:, 2] - z0
    peak = np.maximum.accumulate(height)
    t5 = _first((peak > cfg.drop_height) & ~anyc & (height < peak - 0.02))
    if t5 is not None:
        trig["F5"] = t5
    diag["max_height"] = float(np.max(height))

    # F6 disturbed object before grasp
    pre = np.arange(L) < (t_grasp if t_grasp is not None else L)
    disp0 = np.linalg.norm(cube[:, :2] - cube[0, :2], axis=1)
    tilt = tilt_from_quat_xyzw(priv["cube_quat"])
    t6 = _first(pre & ((disp0 > cfg.disturb_disp) | (tilt > math.radians(cfg.disturb_tilt_deg))))
    if t6 is not None:
        trig["F6"] = t6
    diag["max_pregrasp_disp"] = float(np.max(np.where(pre, disp0, 0.0)))

    # F7 unstable motion: action jerk or arm joint velocity over limit for more than N steps.
    # Joint-limit contact is recorded but does not trigger F7: on Isaac the scripted expert rests
    # joint 6 (wrist) on its upper stop for ~20% of steps while succeeding (scripts/joint_limits.py).
    a = actions[:, :6].astype(np.float64)
    jerk = np.zeros(L)
    if L >= 3:
        jerk[2:] = np.linalg.norm(a[2:] - 2 * a[1:-1] + a[:-2], axis=1)
    jv = np.max(np.abs(priv["joint_vel"][:, :N_ARM_JOINTS]), axis=1)  # arm only, not fingers
    b_jerk = jerk > cfg.jerk_limit
    b_jv = jv > cfg.joint_vel_limit
    b_lim = priv["at_joint_limit"] > 0.5
    bad = b_jerk | b_jv
    run = _run_lengths(bad)  # sustained: more than N CONSECUTIVE bad steps
    t7 = _first(run > cfg.unstable_steps)
    if t7 is not None:
        trig["F7"] = t7
    diag["mean_jerk"] = float(jerk.mean())
    # Which signal drives F7 (fraction of steps over each limit) and the longest bad run.
    diag["frac_jerk_over"] = float(b_jerk.mean())
    diag["frac_jointvel_over"] = float(b_jv.mean())
    diag["frac_at_joint_limit"] = float(b_lim.mean())
    diag["max_unstable_run"] = float(run.max()) if L else 0.0
    diag["grasp_t"] = float(t_grasp) if t_grasp is not None else float("nan")

    flags = [c for c in CODES if c in trig]
    if success:
        return FailureLabel(None, flags, None, diag)
    if not trig:
        trig["F8"] = L - 1
        flags = ["F8"]
    order = {c: i for i, c in enumerate(CODES)}
    outcome = {c: t for c, t in trig.items() if c in OUTCOME_CODES}
    pool = outcome or trig  # F7 (or F8) only when no outcome predicate fired
    label = min(pool, key=lambda c: (pool[c], order[c]))
    return FailureLabel(label, flags, trig[label], diag)
