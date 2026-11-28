#!/usr/bin/env python
"""Summarize a scaling experiment (Exp 1): per-seed CSV, mean and 95% CI per (regime, N),
success by friction bin, and a plot. Reads only metrics.json / val_report.json files.

  python scripts/summarize_scaling.py --config configs/env/isaac.yaml \
      --config configs/experiment/exp1_scaling.yaml --root runs/tottori/runs/exp1_scaling \
      --expert runs/tottori/runs/calibration/expert_sweep.json --out-dir docs/results

Validation-split numbers (development only; the test split is untouched).
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fdrl.cli import base_parser, config_from_args
from fdrl.conditions import CellGrid

# Two-sided 95% Student-t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(x: list[float]) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=float)
    if len(a) < 2:
        return float(a.mean()), 0.0, 0.0
    sd = float(a.std(ddof=1))
    return float(a.mean()), sd, T95.get(len(a) - 1, 1.96) * sd / math.sqrt(len(a))


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--root", required=True, help="experiment directory containing scaling/")
    p.add_argument("--expert", default=None, help="calibration expert_sweep.json (optional)")
    p.add_argument("--out-dir", default="docs/results")
    args = p.parse_args()
    cfg = config_from_args(args)
    grid = CellGrid(cfg.conditions)
    root = Path(args.root) / "scaling"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = cfg.experiment.name
    n_mu = cfg.conditions.n_mu_bins

    rows = []
    for mpath in sorted(root.glob("R*/N*/seed*/metrics.json")):
        m = json.loads(mpath.read_text())
        rep = json.loads((mpath.parent / "val_report.json").read_text())
        succ, tot, fails = [0] * n_mu, [0] * n_mu, defaultdict(int)
        for cell, c in rep["per_cell"].items():
            mb = grid.bins(int(cell))[2]
            succ[mb] += c["successes"]
            tot[mb] += c["n"]
            for k, v in c["failure_counts"].items():
                fails[k] += v
        row = {"regime": m["regime"], "n_demos": m["n"], "seed": m["pipeline_seed"],
               "val_success": round(m["val_success"], 5), "train_seconds": round(m["train_seconds"], 1)}
        for b in range(n_mu):
            row[f"val_success_mu{b}"] = round(succ[b] / tot[b], 5) if tot[b] else ""
        row["failure_counts"] = " ".join(f"{k}:{v}" for k, v in sorted(fails.items()))
        rows.append(row)
    if not rows:
        print(f"no runs under {root}", file=sys.stderr)
        return 1
    rows.sort(key=lambda r: (r["regime"], r["n_demos"], r["seed"]))
    with open(out / f"{name}_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    regimes = sorted({r["regime"] for r in rows})
    sizes = sorted({r["n_demos"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[(r["regime"], r["n_demos"])].append(r)

    print("## Overall validation success (mean ± 95% CI over seeds)\n")
    print("| N demos | " + " | ".join(regimes) + " |")
    print("|---|" + "---|" * len(regimes))
    stats = {}
    for n in sizes:
        cells = []
        for reg in regimes:
            v = [r["val_success"] for r in by[(reg, n)]]
            mu, sd, h = mean_ci(v)
            stats[(reg, n)] = (mu, h)
            cells.append(f"{mu:.3f} ± {h:.3f} (n={len(v)})")
        print(f"| {n} | " + " | ".join(cells) + " |")

    if len(regimes) == 2:
        a, b = regimes
        print(f"\n## Paired difference {b} − {a} (same seed)\n\n| N demos | mean ± 95% CI |\n|---|---|")
        for n in sizes:
            pa = {r["seed"]: r["val_success"] for r in by[(a, n)]}
            pb = {r["seed"]: r["val_success"] for r in by[(b, n)]}
            d = [pb[s] - pa[s] for s in sorted(pa.keys() & pb.keys())]
            mu, _, h = mean_ci(d)
            print(f"| {n} | {mu:+.3f} ± {h:.3f} |")

    expert = None
    if args.expert:
        cells = json.loads(Path(args.expert).read_text())["cells"]
        eb = defaultdict(list)
        for c in cells.values():
            if not c["holdout"]:
                eb[c["bins"][2]].append(c["expert_success"])
        expert = [float(np.mean(eb[b])) for b in range(n_mu)]
    edges = np.exp(grid.logmu_edges)
    print("\n## Validation success by friction bin (mean over seeds)\n")
    hdr = [f"μ bin {b} [{edges[b]:.2f}, {edges[b + 1]:.2f})" for b in range(n_mu)]
    print("| regime | N demos | " + " | ".join(hdr) + " |")
    print("|---|---|" + "---|" * n_mu)
    if expert:
        print("| scripted expert | – | " + " | ".join(f"{e:.3f}" for e in expert) + " |")
    for reg in regimes:
        for n in sizes:
            vals = [np.mean([r[f"val_success_mu{b}"] for r in by[(reg, n)]]) for b in range(n_mu)]
            print(f"| {reg} | {n} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"R1": "#c0504d", "R2": "#4f81bd"}
    for reg in regimes:
        mu = [stats[(reg, n)][0] for n in sizes]
        h = [stats[(reg, n)][1] for n in sizes]
        axes[0].errorbar(sizes, mu, yerr=h, marker="o", capsize=3, label=reg, color=colors.get(reg))
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(sizes, [str(s) for s in sizes])
    axes[0].set_xlabel("demonstrations (N)")
    axes[0].set_ylabel("validation success (32 training cells)")
    axes[0].set_title("Overall (mean ± 95% CI over seeds)")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    styles = ["-", "--", ":"]
    for reg in regimes:
        for b in range(n_mu):
            vals = [np.mean([r[f"val_success_mu{b}"] for r in by[(reg, n)]]) for n in sizes]
            axes[1].plot(sizes, vals, styles[b % 3], marker=".", color=colors.get(reg), label=f"{reg} μ bin {b}")
    if expert:
        for b in range(n_mu):
            axes[1].axhline(expert[b], color="k", ls=styles[b % 3], lw=0.8, alpha=0.6)
        axes[1].text(sizes[0], expert[-1] + 0.02, "black lines: scripted expert per μ bin", fontsize=8)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(sizes, [str(s) for s in sizes])
    axes[1].set_xlabel("demonstrations (N)")
    axes[1].set_title("By friction bin (mean over seeds)")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=130)
    print(f"\nwrote {out / f'{name}_per_seed.csv'} and {out / f'{name}.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
