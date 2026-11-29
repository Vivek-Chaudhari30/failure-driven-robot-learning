#!/usr/bin/env python
"""Which arm joint trips the F7 'at joint limit' / 'joint velocity' flags, and is it real?

In the first Isaac check, ~20% of episode steps were flagged "arm joint at limit" and ~8% "joint
velocity over limit". This prints:
  * per joint: soft limits used by the flag, hard limits (if exposed), default pose, and the
    margin of the default pose to each limit;
  * per joint, from rollouts: share of steps within 1e-3 rad of a soft limit (what the flag
    uses), share within 0.05 rad, closest approach, and share of steps over the velocity limit;
  * the same flag rate at reset (step 0), for successes vs failures, and per position quadrant /
    yaw bin.

  python scripts/joint_limits.py --config configs/env/isaac.yaml sim.num_envs=256 --n-per-cell 8 \
      [--policy runs/labelcheck/policy.pt]

The scripted expert always runs; --policy adds a BC policy. Validation episodes only.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fdrl.cli import base_parser, config_from_args
from fdrl.conditions import CellGrid, eval_plan
from fdrl.expert.scripted import ScriptedExpert
from fdrl.sim.base import make_backend
from fdrl.sim.rollout import rollout

FLAG_EPS = 1e-3  # same margin as the adapter's at_joint_limit
NEAR_EPS = 0.05


def _np(x):
    if x is None:
        return None
    if hasattr(x, "numpy") and not hasattr(x, "detach"):
        try:
            return np.asarray(x.numpy())  # Warp array
        except Exception:
            pass
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def robot_limits(be) -> dict:
    """Joint names, soft/hard limits and default pose from the Isaac robot (env 0), if available."""
    out: dict = {}
    u = getattr(be, "u", None)
    if u is None:
        return out
    robot = u.scene["robot"]
    out["names"] = list(getattr(robot, "joint_names", []) or getattr(robot.data, "joint_names", []))
    d = robot.data
    for key, attrs in {"soft": ("soft_joint_pos_limits",),
                       "hard": ("joint_pos_limits", "default_joint_pos_limits", "joint_limits", "default_joint_limits"),
                       "default": ("default_joint_pos",)}.items():
        for a in attrs:
            try:
                v = _np(getattr(d, a))
            except Exception:
                v = None
            if v is not None:
                out[key] = v[0].tolist()
                out[key + "_attr"] = a
                break
    for a in ("joint_vel_limits", "soft_joint_vel_limits"):
        try:
            v = _np(getattr(d, a))
        except Exception:
            v = None
        if v is not None:
            out["vel_limits"] = v[0].tolist()
            out["vel_limits_attr"] = a
            break
    return out


def analyse(res, grid: CellGrid, soft: np.ndarray | None, jv_limit: float, n_arm: int = 7) -> dict:
    jp = np.concatenate([r.privileged["joint_pos"][:, :n_arm] for r in res])  # [S, 7]
    jv = np.concatenate([np.abs(r.privileged["joint_vel"]) for r in res])  # [S, 9]
    flag = np.concatenate([r.privileged["at_joint_limit"] for r in res]) > 0.5
    out: dict = {"episodes": len(res), "steps": int(jp.shape[0]),
                 "success": float(np.mean([r.success for r in res])),
                 "flag_rate_all_steps": float(flag.mean()),
                 "flag_rate_step0": float(np.mean([r.privileged["at_joint_limit"][0] > 0.5 for r in res]))}
    jv_over = jv > jv_limit
    out["jointvel_over_rate"] = float(jv_over.any(axis=1).mean())
    out["jointvel_over_by_joint"] = jv_over.mean(axis=0).round(4).tolist()
    out["jointvel_p99_by_joint"] = np.percentile(jv.astype(np.float64), 99, axis=0).round(3).tolist()
    if soft is not None:
        lo, hi = soft[:n_arm, 0], soft[:n_arm, 1]
        m_lo, m_hi = jp - lo, hi - jp
        out["per_joint"] = [{
            "at_lower": float((m_lo[:, j] <= FLAG_EPS).mean()), "at_upper": float((m_hi[:, j] <= FLAG_EPS).mean()),
            "near_lower": float((m_lo[:, j] <= NEAR_EPS).mean()), "near_upper": float((m_hi[:, j] <= NEAR_EPS).mean()),
            "min_margin_lower": float(m_lo[:, j].min()), "min_margin_upper": float(m_hi[:, j].min()),
            "pos_min": float(jp[:, j].min()), "pos_max": float(jp[:, j].max())} for j in range(n_arm)]
    by_succ = defaultdict(list)
    by_bin = defaultdict(list)
    for r in res:
        f = float((r.privileged["at_joint_limit"] > 0.5).mean())
        by_succ["success" if r.success else "failure"].append(f)
        q, yb, _ = grid.bins(grid.cell_of(r.condition))
        by_bin[f"quadrant{q}_yaw{yb}"].append(f)
    out["flag_rate_by_outcome"] = {k: round(float(np.mean(v)), 4) for k, v in by_succ.items()}
    out["flag_rate_by_pos_yaw"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_bin.items())}
    return out


def show(name: str, s: dict, names: list[str]) -> None:
    print(f"\n=== {name}: {s['episodes']} episodes, success {s['success']:.3f}")
    print(f"at-limit flag: {s['flag_rate_all_steps']:.3f} of steps; at reset (step 0): {s['flag_rate_step0']:.3f}; "
          f"by outcome {s['flag_rate_by_outcome']}")
    print(f"joint-velocity flag: {s['jointvel_over_rate']:.3f} of steps; share over limit by joint "
          f"{s['jointvel_over_by_joint']}; p99 |vel| by joint {s['jointvel_p99_by_joint']}")
    if "per_joint" in s:
        print("joint                 at_lo  at_hi  near_lo near_hi  min_margin_lo  min_margin_hi   pos range")
        for j, pj in enumerate(s["per_joint"]):
            nm = names[j] if j < len(names) else f"joint{j}"
            print(f"{nm:20s} {pj['at_lower']:6.3f} {pj['at_upper']:6.3f} {pj['near_lower']:7.3f} {pj['near_upper']:7.3f} "
                  f"{pj['min_margin_lower']:13.4f} {pj['min_margin_upper']:14.4f}   [{pj['pos_min']:.3f}, {pj['pos_max']:.3f}]")
    print("flag rate by position quadrant / yaw bin:", s["flag_rate_by_pos_yaw"])


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--policy", default=None, help="optional BC policy.pt")
    p.add_argument("--pipeline-seed", type=int, default=0)
    p.add_argument("--n-per-cell", type=int, default=8)
    p.add_argument("--out", default="runs/joint_limits.json")
    args = p.parse_args()
    cfg = config_from_args(args)
    grid = CellGrid(cfg.conditions)
    be = make_backend(cfg)  # Isaac must start before torch is imported

    lim = robot_limits(be)
    names = lim.get("names", [])
    soft = np.asarray(lim["soft"]) if "soft" in lim else None
    if lim:
        print(f"robot joints: {names}")
        print(f"soft limits from data.{lim.get('soft_attr')}, hard from data.{lim.get('hard_attr')}, "
              f"velocity limits from data.{lim.get('vel_limits_attr')}")
        print("joint                 soft_lo  soft_hi   hard_lo  hard_hi   default  margin_lo margin_hi  vel_limit")
        for j, nm in enumerate(names):
            s = lim.get("soft", [[np.nan, np.nan]] * len(names))[j]
            h = lim.get("hard", [[np.nan, np.nan]] * len(names))[j]
            dflt = lim.get("default", [np.nan] * len(names))[j]
            vl = lim.get("vel_limits", [np.nan] * len(names))[j]
            print(f"{nm:20s} {s[0]:8.4f} {s[1]:8.4f}  {h[0]:8.4f} {h[1]:8.4f}  {dflt:8.4f}  {dflt - s[0]:9.4f} {s[1] - dflt:9.4f}  {vl:9.3f}")
    else:
        print("backend exposes no robot limits (toy backend): only flag rates are shown")

    items = [(pi.condition, pi.seed) for pi in eval_plan(grid, "val", args.pipeline_seed, args.n_per_cell)]
    ex = ScriptedExpert(cfg.expert, cfg.task, cfg.sim.toy.gripper_open_width)
    summary = {"limits": lim, "joint_vel_limit_used": cfg.failures.joint_vel_limit}
    runs = [("expert", lambda o, pr: ex.act(pr))]
    if args.policy:
        from fdrl.policy.bc import MLPPolicy

        runs.append(("policy", MLPPolicy.load(args.policy, device=cfg.train.device).controller()))
    for name, ctrl in runs:
        res = rollout(be, items, ctrl, cfg.task, record_obs=False)
        summary[name] = analyse(res, grid, soft, cfg.failures.joint_vel_limit)
        show(name, summary[name], names)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1, default=str))
    print(f"\nwrote {args.out}")
    be.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
