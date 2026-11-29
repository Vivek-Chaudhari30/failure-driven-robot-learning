# Failure-Driven Data Selection for Robotic Manipulation

> **Don't collect more data. Diagnose, then collect the right data.**

A research project that asks: *can a robot-learning system figure out which training data it
needs, and does acquiring that data beat acquiring data blindly, at equal cost?*

**Status: running on the lab GPU.** The full pipeline runs on Isaac Lab 3.0 (one NVIDIA RTX A6000).
The first experiment, Exp 1 (baseline scaling, 5 seeds), is done:
[docs/results/EXP1_SCALING.md](docs/results/EXP1_SCALING.md). The acquisition experiments
(Exp 2 onward) have not been run yet. The same code also runs on a laptop with a numpy stand-in
simulator (`sim.backend=toy`); numbers from that backend test the plumbing and are not results.
Problems hit on the GPU and how each was fixed: [GPU run log](#gpu-run-log-problems-and-fixes).

## The idea in 30 seconds

1. Train a behavior-cloning policy for a Franka Panda cube-lift task in simulation.
2. Evaluate it over a controlled **condition space** (cube position, cube yaw, friction) and
   label every failure with sim ground truth (missed grasp, slip, drop, …).
3. **Diagnose** each failing region. Is it a *coverage gap* (more data should help), an
   *observability gap* (the policy can't sense friction, so data won't help), an *expert
   limit*, or a *capacity* issue?
4. Spend a fixed, cost-honest acquisition budget where data is predicted to help. Retrain,
   re-evaluate, repeat.
5. Compare against uniform domain randomization, naive failure replay (AdaDemo-style), coverage
   heuristics and DAgger, under a pre-registered, multi-seed, paired statistical protocol.

"Collect data where the robot fails" alone has **already been shown** (AdaDemo, 2024; DAgger,
2011). Our bet is that **separating data-fixable failures from the rest**, validated against
intervention-defined ground truth, is what makes acquisition efficient. See
[RESEARCH.md §3](RESEARCH.md).

## Quick start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest -q                                                    # 57 tests, sim-free
python scripts/run_experiment.py --config configs/experiment/smoke.yaml   # all strategies, ~30 s
python scripts/analyze.py --config configs/experiment/smoke.yaml          # tables + plots
```

A larger laptop run: `configs/experiment/local_pilot.yaml` (3 seeds, 6 strategies, ~30 min on CPU).

On the lab GPU machines (ssh, no SLURM, no containers), follow
[docs/ENVIRONMENT_SETUP.md §6.3](docs/ENVIRONMENT_SETUP.md): install, run the tests, then
`scripts/isaac_smoke.py` to validate the Isaac Lab adapter before anything else.

## Scripts

| Script | What it does |
|--------|--------------|
| `scripts/check_env.sh` | Read-only machine inspection (GPU, driver, OS, Python, containers, disk, network) |
| `scripts/isaac_smoke.py` | First run on a GPU box: applies conditions θ, checks they read back, runs the expert |
| `scripts/calibrate.py` | Expert success and episode length per cell on calibration seeds (sets `demo_equiv_steps`) |
| `scripts/run_experiment.py` | Runs Exp 1 (scaling), Exp 2 (equal budget) or Exp 4 (iterative) from a config; resumable |
| `scripts/eval.py` | Validation or final **test** evaluation (test requires `--frozen-analysis <git-sha>`) |
| `scripts/analyze.py` | Paired comparisons vs S2, bootstrap CIs, Holm correction, plots |
| `scripts/summarize_scaling.py` | Exp 1 tables, per-seed CSV and figure from the run JSONs |

## Code layout

```
src/fdrl/
  config.py        typed config (dataclasses + YAML)        cli.py       --config / overrides
  conditions.py    Θ, 36 cells, hold-out H, seed streams     episodes.py  rollout -> stored records
  sim/             ONLY place that touches a simulator
    base.py          SimBackend protocol + factory
    obs.py           simulator-agnostic observation (41-D) and privileged-state keys
    toy_lift.py      numpy stand-in (laptop / CI)
    isaaclab_lift.py Isaac Lab 3.0 adapter (validated on an RTX A6000)
    rollout.py       batched rollouts, success/termination, recorder
  expert/scripted.py   state-feedback, friction-aware grasp-lift expert
  data/            schema, HDF5+Parquet episode store, dataset manifests
  policy/bc.py     MLP BC policy, normalizer, ensemble      train.py     fixed-step BC training
  failures.py      taxonomy F1-F8                            evaluate.py  per-cell reports + leakage guards
  intel/           stats, rule-based diagnosis, strategies S0-S7 (+S3b, S4b, S2+, shuffled-S5)
  loop.py          acquisition rounds, cost ledger, experiment orchestration
  analysis/        bootstrap / Holm / IQM / N*(τ) / ρ(τ), plots
configs/           env, expert, policy, strategy, experiment YAMLs
tests/             unit + end-to-end tests (incl. leakage guards)
```

## Documents

| Doc | What it answers |
|-----|-----------------|
| [RESEARCH.md](RESEARCH.md) | Why this matters, which assumptions we rejected, verified literature review, novelty gap, risks, commercialization evidence gaps, IP and licensing |
| [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) | Falsifiable hypotheses H1–H6, task spec, condition space, splits and leakage rules, failure taxonomy, strategies S0–S7, cost accounting, Exp 1–7 + D, statistics |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Closed-loop system design, key decisions and trade-offs, repo layout, data contracts, leakage guards, resource estimates, reuse vs build |
| [ROADMAP.md](ROADMAP.md) | Milestones M0–M9 with dependencies, deliverables, validation checks, exit criteria, go/no-go gate, and the robotics learning roadmap |
| [docs/ENVIRONMENT_SETUP.md](docs/ENVIRONMENT_SETUP.md) | Verified Isaac Lab requirements, the lab machines as inspected, chosen install path, run procedure |
| [docs/results/EXP1_SCALING.md](docs/results/EXP1_SCALING.md) | **First GPU results** (Isaac Lab 3.0, RTX A6000): BC scaling curves for skewed vs uniform data, 5 seeds, runtime, N0 decision, known issues |

## Key decisions (with the reasoning in the linked docs)

| Decision | Choice | Why |
|----------|--------|-----|
| Simulator | Isaac Lab on the lab's RTX A6000 / RTX 6000 Ada machines; numpy stand-in for laptop and CI | Isaac Sim doesn't run on macOS; the stand-in keeps 90% of the code testable anywhere ([ENVIRONMENT_SETUP](docs/ENVIRONMENT_SETUP.md)) |
| Policy | MLP behavior cloning, state observations, fixed training protocol | The question is about demonstrations, not RL or perception ([RESEARCH §2](RESEARCH.md)) |
| Expert | Scripted, state-feedback, privileged | Cheap, consistent, can relabel any state (enables DAgger) |
| Condition factors | Cube position + yaw (observable), friction (latent) | Plants known root causes so the diagnosis can be checked |
| Budget unit | Sim steps: expert attempts incl. rejected ones, plus policy rollouts used for acquisition | Hard demos cost more; failure-driven methods spend extra compute |
| Deciding regime | Uniform initial data (R2) | Beating skewed data alone is easy and not convincing |

## GPU run log: problems and fixes

What went wrong while bringing the pipeline up on Isaac Lab 3.0 (lab machine `tottori`, Ubuntu
24.04, RTX A6000 48 GB, driver 595.99), and how each problem was fixed. Listed in the order we
hit them. Full setup notes: [ENVIRONMENT_SETUP §6.4](docs/ENVIRONMENT_SETUP.md).

| # | Problem (what we saw) | Cause | Fix | Commit |
|---|---|---|---|---|
| 1 | Isaac Lab 3.0 would not install on most lab machines | They run Ubuntu 20.04 (glibc 2.31, driver 550–555); Isaac Lab 3.0 needs a newer OS | Used `tottori` (Ubuntu 24.04). Installed with `uv` into a venv on local disk (`/tmp`), not NFS home | – |
| 2 | Adapter could not read robot and cube state | Isaac Lab 3.0 returns **Warp arrays**, not torch tensors | Convert Warp arrays to numpy in the adapter | `649a9c0` |
| 3 | The arm barely moved; the expert never reached the cube | Isaac's relative IK re-anchors each command at the current, lagging hand pose, so only ~10% of each action happened | Integrate actions into a target pose and command (target − current), with a capped lead | `9de0c94` |
| 4 | Expert stalled while descending onto the cube | A real arm drifts sideways while moving down; the strict alignment check stopped the descent | Descend hysteresis: keep descending inside looser bounds and correct xy on the way down | `601a415` |
| 5 | Expert success too low at some frictions | Lift model, friction range and horizon were toy-simulator guesses | Calibrated on calibration seeds only: μ ∈ [0.2, 1.0], horizon 400, friction-aware lift (`grip_accel_per_mu` 36). Expert success 0.34 / 0.93 / 0.93 by friction bin; the lowest bin is infeasible by design | `912cb2c`, `a2db034` |
| 6 | A run printed nothing and was still "running" ~21 h later | The Isaac app was never closed, so the process hung after finishing, and stdout was buffered inside `tee` | Close the simulator in a `finally` block, add a timestamped, flushed progress log, run with `python -u` | `ef80042` |
| 7 | Startup crash (exit code 139, segfault in Omniverse telemetry) or a hang with 0 MB GPU memory | `torch` / `pyarrow` / `h5py` were imported **before** the Isaac app started | Start Isaac first, import heavy modules after. A test fails if they get imported at startup | `1992176` |
| 8 | After Exp 1, >99% of policy failures were labelled **F7 "unstable motion"**, hiding the real causes | F7 counted bad steps scattered over the whole 400-step episode, and the earliest label won, so F7 almost always came first | F7 now needs > 10 *consecutive* bad steps and is the main label only when no outcome failure (F1–F6) happened. Each episode also records which signal fired | `abd7f2d` |
| 9 | After fix 8, ~20% of steps were still flagged "arm joint at limit", so F7 still fired on most failures with no outcome label | `scripts/joint_limits.py`: the limits are the real hard stops and the check is correct, but almost all flags are **joint 6 (wrist) resting on its upper stop**, which the scripted expert also does on 20.5% of its steps while succeeding. Normal reaching, not instability | Joint-limit contact no longer triggers F7 (still recorded per episode). The joint-speed check now covers only the 7 arm joints | `this commit` |

**Check of fix 8 on the GPU** (one Exp 1 policy, R2 / 800 demos / seed 0, 3,200 validation
episodes). Success is unchanged at 0.649 (was 0.648), so only the labels changed:

| Label | Before | After |
|---|---|---|
| F7 unstable motion | 1126 | 313 |
| F4 slip | 1 | **391** |
| F6 knocked the cube before grasping | 0 | **306** |
| F2 misaligned grasp | 0 | 67 |
| F1 never reached the cube | 0 | 33 |
| F5 drop | 0 | 12 |
| F3 missed grasp | 0 | 1 |

The real failure modes are now visible: slipping during the lift (the policy cannot see friction)
and knocking the cube before grasping.

**Still open**

- **Joints 1 and 3 spin.** Joint speed is over 2 rad/s on ~7% of policy steps, almost all on
  joints 1 and 3 (p99 ≈ 4 rad/s; both swing across their full ±2.9 rad range). The expert shows
  the same full-range swings. Likely cause: when joint 2 passes 0, joints 1 and 3 line up and the
  relative-IK controller lets them spin against each other. This is a controller issue; F7 still
  counts it as unstable motion. Not fixed yet.
- The expert drops to 0.75 at μ = 1.0 (mostly F6 / F1); feasible bins are just under the 95% target.
- Exp 1: R1 at 50 demos scores lower than at 25 (0.29 vs 0.37). Not explained yet.

**Operating tips learned on the way**

- Run inside `tmux` so an ssh drop does not kill the run; log with `python -u ... 2>&1 | tee run.log`.
- Piping through `grep` delays output; use `grep --line-buffered`, or no filter.
- Ctrl-C does not stop a stuck Isaac process. From another tmux window: `pkill -9 -f run_experiment.py`.
- Copy only the small JSON results off the machine (`rsync --include='*.json'`); runs stay out of git.

## Repository policy

- No datasets, checkpoints, videos, run outputs or secrets in git (`.gitignore` enforces the common cases).
- Keep the GitHub repo **private** until you and your advisor agree otherwise (IP: [RESEARCH §7](RESEARCH.md)).
- Every reported number must trace to a run directory with its config, git SHA, seeds and environment metadata (`runs/<exp>/run_meta.json`).
- Negative results are reported. The pre-registration is tagged `prereg-v1` before headline runs.
