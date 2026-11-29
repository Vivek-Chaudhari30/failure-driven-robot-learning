# Exp 1 — Baseline scaling on Isaac Lab (GPU run, 2026-11-28)

First full experiment on the real simulator. It answers: how does behavior-cloning success grow
with the number of expert demonstrations, for skewed (R1) and uniform (R2) initial data? It also
fixes the initial dataset size N0 for the acquisition experiments (EXPERIMENT_DESIGN §10, Exp 1).

> All numbers are on the **validation** split (development only). The held-out test split has
> not been touched. 5 of the 10 planned pipeline seeds have been run.

![Exp 1 scaling curves](exp1_scaling.png)

## 1. Hardware and software

| | |
|---|---|
| GPU | 1 × **NVIDIA RTX A6000**, 48 GB (47 GiB usable), Ampere `sm_86`, `cuda:0` |
| Machine | shared lab workstation `tottori`, Ubuntu 24.04 (glibc 2.39, Linux 7.0) |
| Driver / CUDA | NVIDIA driver 595.99 (CUDA 13.2 driver API), CUDA toolkit 12.9 (Warp) |
| Simulator | **Isaac Lab 3.0.0** on Isaac Sim 6.2.0, PhysX, headless |
| Task | `IsaacContrib-Lift-Cube-Franka-IK-Rel` (Franka Panda, relative IK, cube lift) |
| Parallel envs | 256 simulated arms in one process |
| Python / PyTorch | Python 3.12.16, PyTorch 2.11.0+cu130 (policy training on the same GPU) |
| Code | commit `1992176` (clean tree), recorded in `run_meta.json` of the run |

Install and machine notes: [ENVIRONMENT_SETUP §6.4](../ENVIRONMENT_SETUP.md).

## 2. What was run

```bash
python -u scripts/run_experiment.py --config configs/env/isaac.yaml \
  --config configs/experiment/exp1_scaling.yaml 'experiment.pipeline_seeds=[0]' sim.num_envs=256
python -u scripts/run_experiment.py --config configs/env/isaac.yaml \
  --config configs/experiment/exp1_scaling.yaml 'experiment.pipeline_seeds=[1,2,3,4]' sim.num_envs=256
```

For each regime (R1, R2) and pipeline seed (0–4):

1. **Collect** a pool of 1600 accepted demonstrations from the scripted, privileged,
   friction-aware expert (`configs/env/isaac.yaml`: horizon 400 steps at 50 Hz, μ ∈ [0.2, 1.0]).
   Rejected (failed) expert attempts are counted in the cost.
   - R1 "skewed": position σ = 3 cm and yaw σ = 10° around nominal, friction log-uniform in
     [0.6, 1.0] (no low-friction data).
   - R2 "uniform": uniform over the whole condition space.
2. **Train** a fresh BC policy on the first N demos of that pool, N ∈ {25, 50, 100, 200, 400,
   800, 1600} (nested subsets). MLP 3×512, 41-D state observation (no friction input),
   50k steps, batch 256, Adam 3e-4.
3. **Evaluate** each policy on the validation split: 100 episodes in each of the 32 training
   cells (3,200 episodes, ≈1.06 M sim steps per policy). The 4 compositional hold-out cells
   are not used here.

70 policies in total (2 regimes × 7 sizes × 5 seeds).

## 3. Runtime and cost

| Step | Time | Notes |
|---|---|---|
| Isaac start-up | ~1 min | once per process |
| Collect R1 pool (1600 demos) | ~1 min | 1792 attempts, 89% accepted, 325–332 k sim steps |
| Collect R2 pool (1600 demos) | ~1.2 min | 2304 attempts, 69% accepted, 569–609 k sim steps |
| Train one policy | 74–81 s | 50k gradient steps on the A6000 |
| Evaluate one policy | ~90 s | 3,200 episodes across 256 parallel envs |
| One seed (both regimes, 14 policies) | ~41 min | |
| **Whole experiment (5 seeds)** | **~3.5 h** | seed 0: 2,483 s; seeds 1–4: 9,972 s |

R2 data costs ~1.8× more sim steps than R1 for the same number of demos, because uniform
conditions include hard low-friction cases where the expert often fails.

## 4. Results

### 4.1 Overall validation success (mean ± 95% CI over 5 seeds)

| N demos | R1 (skewed) | R2 (uniform) | R2 − R1 (paired) |
|---|---|---|---|
| 25 | 0.371 ± 0.029 | 0.403 ± 0.094 | +0.032 ± 0.098 |
| 50 | 0.292 ± 0.083 | 0.444 ± 0.088 | **+0.152 ± 0.138** |
| 100 | 0.423 ± 0.073 | 0.560 ± 0.078 | **+0.136 ± 0.105** |
| 200 | 0.542 ± 0.056 | 0.619 ± 0.045 | +0.077 ± 0.087 |
| 400 | 0.604 ± 0.030 | 0.660 ± 0.031 | **+0.055 ± 0.046** |
| 800 | 0.666 ± 0.027 | 0.671 ± 0.025 | +0.005 ± 0.034 |
| 1600 | 0.655 ± 0.010 | 0.645 ± 0.013 | −0.010 ± 0.016 |

Bold: the 95% CI of the paired difference excludes zero.

### 4.2 By friction bin (mean over 5 seeds)

| | μ [0.20, 0.34) | μ [0.34, 0.58) | μ [0.58, 1.00) |
|---|---|---|---|
| Scripted expert (calibration) | 0.355 | 0.920 | 0.936 |
| R1, N = 100 | 0.211 | 0.552 | 0.519 |
| R1, N = 800 | 0.375 | 0.821 | 0.817 |
| R1, N = 1600 | 0.370 | 0.806 | 0.803 |
| R2, N = 100 | 0.295 | 0.712 | 0.686 |
| R2, N = 800 | 0.381 | 0.835 | 0.813 |
| R2, N = 1600 | 0.366 | 0.797 | 0.785 |

Every (regime, N, seed) row, including per-bin success and failure-label counts, is in
[exp1_scaling_per_seed.csv](exp1_scaling_per_seed.csv).

## 5. What this shows

1. **Success saturates at ~0.66 by N ≈ 800** in both regimes; 1600 demos are no better
   (slightly lower, within noise for R1).
2. **Uniform data beats skewed data only in the small-data regime** (N = 50–400, +0.06 to
   +0.15); the gap is gone by N = 800. This is the range where *which* data you collect matters.
3. **The plateau is not a data-volume problem.**
   - In the feasible friction bins the policy reaches ~0.80–0.83 vs the expert's ~0.93, and the
     ~11-point gap does not shrink from 800 to 1600 demos. Likely causes are capacity,
     compounding error, or the policy not observing friction. Exp D / the diagnosis must tell
     these apart.
   - In the low-friction bin the policy (~0.37) already matches the expert (~0.36): it is
     expert-limited, and more demonstrations cannot help there.
4. **Decision: N0 = 100.** At N = 100 the policy is well below the plateau in both regimes
   (R1 0.42, R2 0.56), and N0 plus the planned budget of 100 demo-equivalents still sits on the
   rising part of the curve, so acquisition strategies have room to differ.

## 6. Known issues and caveats (not hidden)

- **Failure labels are dominated by F7 (unstable motion).** At N = 1600, over 99% of policy
  failures in both regimes (11,203 of 11,213) are labelled F7, which masks the underlying cause (missed grasp, slip, drop).
  **Fixed in code after this run:** F7 now needs more than 10 *consecutive* bad steps (it
  previously counted scattered ones over the whole episode) and is the primary label only when
  no outcome failure (F1–F6) occurred. Each episode also records which signal (jerk, joint
  velocity, joint limit) drove it. A later fix removed joint-limit contact from F7 (the expert rests
  the wrist on its stop for ~20% of steps) and limited the joint-speed check to the 7 arm joints.
  The failure counts in the CSV still use the old rule; success rates are unaffected.
- **R1 at N = 50 is lower than at N = 25** (0.29 vs 0.37 mean over seeds). Not explained yet.
- **Expert reference is approximate.** It comes from calibration with 10 episodes per cell
  (~110 per friction bin) and is below the 95% target in feasible bins; the expert also drops at
  μ = 1.0 (0.75, F6/F1). See ENVIRONMENT_SETUP §6.4.
- 5 of 10 planned seeds; validation split only; single task; simulation only (no hardware).

## 7. Reproduce the tables and figure

Run outputs are not committed (repository policy). With the JSON results copied locally:

```bash
python scripts/summarize_scaling.py --config configs/env/isaac.yaml \
  --config configs/experiment/exp1_scaling.yaml --root runs/tottori/runs/exp1_scaling \
  --expert runs/tottori/runs/calibration/expert_sweep.json --out-dir docs/results
```
