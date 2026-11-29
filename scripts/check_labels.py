#!/usr/bin/env python
"""Check the failure labels on real rollouts before Exp2 (are F7/F8 still hiding the causes?).

Rolls out one or more saved policies, and the scripted expert, on the validation episodes of a
pipeline seed, then labels every episode twice: with the current rule and with the Exp1 rule
(F7 = more than N scattered bad steps, and it could win the primary label). Prints, per policy:

  * failure-label counts, current rule vs Exp1 rule;
  * the share of failures left without an outcome cause (primary label F7 or F8);
  * what those unexplained failures look like (closest approach, grasp reached, lift height);
  * which signal drives F7 (jerk / joint velocity / joint limit);
  * the same per friction bin;
and a verdict. The expert should almost never be flagged F7; if it is, the limits are too tight.

  python scripts/check_labels.py --config configs/env/isaac.yaml \
      --config configs/experiment/exp1_scaling.yaml sim.num_envs=256 \
      --pipeline-seed 0 --n-per-cell 30 \
      --policy runs/exp1_scaling/scaling/R1/N100/seed0/policy.pt \
      --policy runs/exp1_scaling/scaling/R1/N1600/seed0/policy.pt

Validation split only. Writes a JSON summary to --out.
"""
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fdrl.cli import base_parser, config_from_args
from fdrl.conditions import CellGrid, eval_plan
from fdrl.failures import OUTCOME_CODES, label_episode
from fdrl.sim.base import make_backend

UNEXPLAINED = ("F7", "F8")


def _bad_steps(priv: dict, actions: np.ndarray, fc) -> np.ndarray:
    """Per-step 'unstable' mask under the Exp1 rule (jerk, all 9 joint velocities, joint limit)."""
    a = actions[:, :6].astype(np.float64)
    jerk = np.zeros(a.shape[0])
    if a.shape[0] >= 3:
        jerk[2:] = np.linalg.norm(a[2:] - 2 * a[1:-1] + a[:-2], axis=1)
    jv = np.max(np.abs(priv["joint_vel"]), axis=1)
    return (jerk > fc.jerk_limit) | (jv > fc.joint_vel_limit) | (priv["at_joint_limit"] > 0.5)


def old_label(priv: dict, actions: np.ndarray, success: bool, task, fc) -> str | None:
    """Primary label under the Exp1 rule (before commit abd7f2d).

    Exp1: F7 fired once the CUMULATIVE count of bad steps exceeded unstable_steps, and the primary
    label was the earliest trigger over F1..F8 (ties by code order, so an outcome wins a tie)."""
    if success:
        return None
    no_f7 = dataclasses.replace(fc, unstable_steps=10**9)
    fl = label_episode(priv, actions, False, task, no_f7)  # earliest outcome, or F8 if none
    cum = np.cumsum(_bad_steps(priv, actions, fc))
    hit = np.flatnonzero(cum > fc.unstable_steps)
    if hit.size == 0:
        return fl.label
    t7 = int(hit[0])
    if fl.label in OUTCOME_CODES and fl.t <= t7:
        return fl.label
    return "F7"


def summarize(results, grid: CellGrid, cfg) -> dict:
    """Label counts (current and Exp1 rule), unexplained share, and diagnostics."""
    fc, task = cfg.failures, cfg.task
    rows = []
    for r in results:
        fl = label_episode(r.privileged, r.actions, r.success, task, fc)
        rows.append({
            "success": bool(r.success),
            "mu_bin": grid.bins(grid.cell_of(r.condition))[2],
            "new": fl.label,
            "old": old_label(r.privileged, r.actions, r.success, task, fc),
            "flags": fl.flags,
            "diag": fl.diag,
            "gripper_closed": bool((r.actions[:, 6] < 0).any()),
        })

    def block(rs: list[dict]) -> dict:
        fails = [x for x in rs if not x["success"]]
        n_f = len(fails)
        unexpl = [x for x in fails if x["new"] in UNEXPLAINED]
        succ = [x for x in rs if x["success"]]

        def mean(key, src):
            v = np.array([x["diag"].get(key, np.nan) for x in src], dtype=np.float64)
            return float(np.nanmean(v)) if np.isfinite(v).any() else None

        f7_eps = [x for x in rs if "F7" in x["flags"]]
        return {
            "episodes": len(rs),
            "success_rate": len(succ) / len(rs) if rs else None,
            "failures": n_f,
            "labels_now": dict(sorted(Counter(x["new"] for x in fails).items())),
            "labels_exp1_rule": dict(sorted(Counter(x["old"] for x in fails).items())),
            "unexplained_share": len(unexpl) / n_f if n_f else 0.0,
            "f7_flag_rate_all": len(f7_eps) / len(rs) if rs else 0.0,
            "f7_flag_rate_successes": (sum("F7" in x["flags"] for x in succ) / len(succ)) if succ else None,
            "f7_driver": {k: mean(k, f7_eps) for k in
                          ("frac_jerk_over", "frac_jointvel_over", "frac_at_joint_limit", "max_unstable_run")}
            if f7_eps else None,
            "unexplained_profile": {
                "n": len(unexpl),
                "closed_gripper_frac": float(np.mean([x["gripper_closed"] for x in unexpl])) if unexpl else None,
                "reached_two_finger_contact_frac":
                    float(np.mean([np.isfinite(x["diag"]["grasp_t"]) for x in unexpl])) if unexpl else None,
                "mean_min_ee_cube_dist_m": mean("min_ee_cube_dist", unexpl),
                "mean_max_height_m": mean("max_height", unexpl),
            },
        }

    out = {"all": block(rows)}
    for mb in sorted({x["mu_bin"] for x in rows}):
        out[f"mu_bin{mb}"] = block([x for x in rows if x["mu_bin"] == mb])
    return out


def verdict(policy_summ: dict, expert_summ: dict | None, max_unexplained: float, max_expert_f7: float) -> list[str]:
    msgs, ok = [], True
    u = policy_summ["all"]["unexplained_share"]
    if u > max_unexplained:
        ok = False
        prof = policy_summ["all"]["unexplained_profile"]
        msgs.append(f"FAIL  {u:.0%} of policy failures are still F7/F8 (limit {max_unexplained:.0%}). "
                    f"They closed the gripper in {prof['closed_gripper_frac'] or 0:.0%} of cases and reached a "
                    f"two-finger grasp in {prof['reached_two_finger_contact_frac'] or 0:.0%}: a failure mode the "
                    "F1-F6 predicates do not cover (e.g. hovering near the cube). Add a predicate for it.")
    else:
        msgs.append(f"OK    {u:.0%} of policy failures are F7/F8 (limit {max_unexplained:.0%}).")
    if expert_summ is not None:
        e = expert_summ["all"]["f7_flag_rate_all"]
        if e > max_expert_f7:
            ok = False
            msgs.append(f"FAIL  the scripted expert is flagged F7 in {e:.0%} of episodes (limit {max_expert_f7:.0%}): "
                        "the jerk / joint-velocity limits are too tight. See f7_driver for which one.")
        else:
            msgs.append(f"OK    expert flagged F7 in {e:.0%} of episodes (limit {max_expert_f7:.0%}).")
    msgs.append("PASS  labels are usable for Exp2." if ok else "STOP  fix the labeler before Exp2.")
    return msgs


def _print(name: str, s: dict) -> None:
    a = s["all"]
    print(f"\n=== {name} ===")
    print(f"success {a['success_rate']:.2f} over {a['episodes']} episodes, {a['failures']} failures")
    print(f"labels now      : {a['labels_now']}")
    print(f"labels Exp1 rule: {a['labels_exp1_rule']}")
    print(f"unexplained (F7/F8 primary): {a['unexplained_share']:.0%}; profile: {a['unexplained_profile']}")
    fs = a["f7_flag_rate_successes"]
    print(f"F7 flag rate: all {a['f7_flag_rate_all']:.0%}, successes {'-' if fs is None else f'{fs:.0%}'}")
    print(f"F7 driver: {a['f7_driver']}")
    for k, b in s.items():
        if k.startswith("mu_bin"):
            print(f"  {k}: success {b['success_rate']:.2f}  labels {b['labels_now']}  "
                  f"unexplained {b['unexplained_share']:.0%}")


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--policy", action="append", default=[], help="policy.pt (repeatable)")
    p.add_argument("--pipeline-seed", type=int, default=0)
    p.add_argument("--n-per-cell", type=int, default=30, help="validation episodes per training cell")
    p.add_argument("--no-expert", action="store_true", help="skip the scripted-expert reference")
    p.add_argument("--max-unexplained", type=float, default=0.25)
    p.add_argument("--max-expert-f7", type=float, default=0.05)
    p.add_argument("--out", default="runs/label_check.json")
    args = p.parse_args()
    if not args.policy and args.no_expert:
        p.error("nothing to check: give --policy and/or drop --no-expert")
    cfg = config_from_args(args)
    grid = CellGrid(cfg.conditions)
    be = make_backend(cfg)  # Isaac must start before torch is imported
    from fdrl.expert.scripted import ScriptedExpert
    from fdrl.policy.bc import MLPPolicy
    from fdrl.sim.rollout import rollout

    plan = eval_plan(grid, "val", args.pipeline_seed, args.n_per_cell)
    items = [(it.condition, it.seed) for it in plan]
    report: dict = {"pipeline_seed": args.pipeline_seed, "n_per_cell": args.n_per_cell,
                    "failure_cfg": dataclasses.asdict(cfg.failures), "policies": {}}

    expert_summ = None
    if not args.no_expert:
        ex = ScriptedExpert(cfg.expert, cfg.task, cfg.sim.toy.gripper_open_width)
        res = rollout(be, items, lambda o, pr: ex.act(pr), cfg.task, record_obs=False)
        expert_summ = summarize(res, grid, cfg)
        report["expert"] = expert_summ
        _print("scripted expert", expert_summ)
        e = expert_summ["all"]["f7_flag_rate_all"]
        print(f"{'OK  ' if e <= args.max_expert_f7 else 'FAIL'}  expert flagged F7 in {e:.0%} of episodes "
              f"(limit {args.max_expert_f7:.0%})")

    for pp in args.policy:
        pol = MLPPolicy.load(pp, device=cfg.train.device)
        res = rollout(be, items, pol.controller(), cfg.task, record_obs=False)
        s = summarize(res, grid, cfg)
        s["verdict"] = verdict(s, expert_summ, args.max_unexplained, args.max_expert_f7)
        report["policies"][pp] = s
        _print(pp, s)
        print("\n".join(s["verdict"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {args.out}")
    be.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
