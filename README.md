# Attention controls for population search

Does the assignment of a search center to a particular individual matter? This repository compares Octopus Camouflage Optimization (OCO), particle swarm optimization (PSO) and differential evolution (DE) using paired starts on noiseless BBOB functions.

**Direct** gives each point its learned center. **Shared** replaces all centers by their mean. **Permuted** preserves the set of centers at the current state and randomly changes their recipients. **Rank** uses one fitness-weighted center. Subsequent trajectories can diverge.

## Start here

Use Python 3.12 in a clean environment. Run commands from the repository root with assertions enabled. Python 3.12 on Linux was used for the experiments. Network access is required for installing dependencies unless they are already available.

```sh
python -m pip install -r requirements.txt
python check.py
python smoke.py
```

- **check.py** works offline with NumPy and pandas alone. It verifies frozen inputs, reconstructs the primary estimates from 24 function-level means per method, and checks 42 paired descriptive intervals. It also reports an **additional**, exploratory leave-one-function-out analysis at 300 evaluations. Each of the 24 deletions retains 1,035 matched starts. The range describes sensitivity to a single omission.
- **smoke.py** tests both transfer optimizers offline, including row reassignment, rank weighting, the shared mean and zero-strength blends. The smaller environment in [transfer/requirements.txt](transfer/requirements.txt) suffices for both commands.
- **python smoke.py --oco** additionally runs one matched start across all 15 methods at 300 evaluations. It needs the full dependencies and the upstream source described below.

For the 300-evaluation panel, 521 of 1,080 Direct runs reached the target, compared with 415 for OCO, 504 for Shared, 527 for Permuted and 554 for Rank. The primary local comparison was Direct versus Shared. Gains over the parent alone cannot isolate individual assignment. See [all methods and both budgets](reference/primary_summary.csv) and [paired estimates](reference/primary_paired.csv).

Success means reducing the initial best error by at least 90%. The initial population of 20 counts toward the budget. A miss is charged the full budget for capped hitting time. Each function has 45 starts across three dimensions, five instances and three repetitions. Intervals use 10,000 paired resamples of the 24 function blocks. The design records are local protocols. They were never publicly preregistered.

## Reproduce the transfer experiment

The PSO and DE implementations are self-contained apart from the dependencies. All 10,800 trajectories use 300 evaluations and instances 31–35. The scalar replay checks a deterministic subset of 240 trajectories.

```sh
python transfer/experiment.py
python transfer/verify.py
python transfer/replay.py
```

Compare the generated files in transfer/ with [summary](reference/transfer_summary.csv) and [contrasts](reference/transfer_contrasts.csv). The summary expresses success as a fraction. The contrast table reports differences in percentage points.

## Reproduce the OCO panel

The first OCO run retrieves two files from the pinned [upstream OCO revision](https://github.com/Farek-Lazhar/OCO/tree/f8fd82b776a447e0eab337e8502386fff3b1b58e). For an offline run, obtain the upstream oco/algorithm.py and oco/utils.py yourself and place them in base/inputs/study/engine/oco/. [core.py](base/inputs/study/engine/core.py) checks their SHA-256 digests before import. The project applies the movement hook locally to this version. No upstream source is distributed here.

Use a separate working copy for new experiments. These scripts write local files, and some training programs replace model weights. The full runs require substantially more time and disk space than the checks. The original scripts use up to seven worker processes. Hardware and library differences can affect trajectories and timings.

```sh
python base/inputs/study/experiment.py
python base/inputs/study/probe.py
python base/inputs/study/analyze.py
```

This produces 32,400 primary trajectories on instances 16–20 at two budgets and the exploratory first-state probe. Compare the summary and paired outputs with reference/primary_*.csv. The reference files contain original aggregated outcomes. The run-level traces are generated locally.

## Training and follow-up experiments

The primary comparison uses frozen project weights. To regenerate the original Direct training states and fit in a separate copy, run the following. Exact numerical reproduction can depend on the platform. Keep a clean copy of all frozen inputs to compare digests.

```sh
python base/inputs/study/engine/teacher.py
python base/inputs/study/engine/learn_move.py
```

For the additional training objectives, run the transfer experiment first. Run the following in sequence from a clean working copy retaining the original Direct weights. The final analysis reads transfer/results.csv. Run clock.py without competing compute jobs. Its local machine.json records platform, CPU and package versions. Its deadlines reflect the local machine.

```sh
python run/train.py
python run/fixed.py
python run/more.py
python run/concentration.py
python run/geometry.py
python run/clock.py
python run/analyze.py
```

These scripts cover 44,280 fixed-budget runs, teacher-state diagnostics and 3,024 timed paths. See the [training plan](run/PLAN.md), [post hoc controls](run/followup.md) and [concentration test](run/concentration.md). Internal revision letters in those records denote study stages.

## Other checks

Run these optional scripts from base/inputs/study/ in a working copy.

| Panel | Execution order |
| --- | --- |
| Residual terms | factorial.py, factorial_check.py |
| Coefficient selection | retune.py, retune_check.py, cross_alpha.py, alpha_check.py |
| Training seeds | Complete the primary panel. Generate engine/states.npz with teacher.py, then copy that file to states.npz in this directory. Run refits.py and refit_check.py. |
| Acoustic inverse problem | Follow the local audio instructions below. Run acoustic_features.py, acoustic.py and acoustic_check.py. |

The acoustic experiment uses Z. Mohamad’s [electric guitar samples](https://github.com/ZulfadhliM/electric-guitar-samples/tree/d9d55a600210e40e6531d4b74891771c0a9a3718). Obtain the WAV files under the source terms, including Git LFS objects. Place the string-1 through string-6 directories under base/inputs/study/audio/. The feature extractor checks the 144 checksums in audio_manifest.csv. Neither the recordings nor the extracted signal data are included. The files named transfer.csv and transfer.npz generated inside the study directory concern the acoustic application only.

## Scope

This is a code and compact reference release. The repository excludes manuscripts, third-party software, raw sound files and bulk run logs. Re-running the scripts generates new logs. The offline checks alone do not constitute independent solver runs. The historical temporal and scalar controls are evaluated with frozen weights. Third-party dependencies and datasets remain subject to their respective terms.
