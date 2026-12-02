# Is CrossQ robust to a weakening body?

Code, configurations, raw results and analysis for a BIOE70077 (Imperial College London)
reinforcement-learning coursework paper by Emily Gan.

**Question.** Does a change in muscle force capacity during training, gradual or sudden, harm
CrossQ, a batch-normalised off-policy actor-critic, more than a constant loss of the same size?

**Hypothesis (pre-registered, H1).** For CrossQ, mean evaluation return over the final 100k training
steps is lower under Drift than under Fixed. Supported if the 95% bootstrap CI of the seed-paired
difference (Fixed minus Drift) lies above zero, contradicted if it lies below zero, inconclusive
otherwise (`HYPOTHESIS.md`).

**Setting.** MyoSuite Hand Reach (39 muscles, 5 fingertip targets), 500k training steps. Every
muscle's fatigued fraction is set by a schedule over training: No fatigue (0), Fixed (0.5 from the
start), Drift (0 to 0.5 over 400k steps) or Sudden (0 to 0.5 at 250k). SAC is the baseline.

**Main results** (CrossQ, mean return over the final 100k steps, seed-paired, 95% bootstrap CI):

| Comparison | Seeds | Difference | Verdict |
|---|---|---|---|
| Cost of fatigue (No fatigue - Fixed) | 8 | 119.3 [46.7, 203.0] | fatigue lowers return |
| H1, drift penalty (Fixed - Drift) | 8 | -32.9 [-103.9, 28.5] | inconclusive, t-interval excludes penalties above 54 |
| H4, sudden penalty (Fixed - Sudden, 255k-350k) | 5 | 31.7 [-7.6, 65.0] | inconclusive, t-interval excludes penalties above 89 |

SAC and two CrossQ variants without batch normalisation did not learn the task, so the role of
batch normalisation could not be isolated. Full results: `tables/hypotheses.md`,
`tables/main_results.md`. The paper is submitted separately.

**Buffer-dilution test (Amendment 5).** A pre-registered repeat of Fixed and Sudden with a 50k
replay buffer instead of 1M was non-informative, because the small buffer impaired learning in both
conditions (Fixed solved 2% of final-window episodes, against 36% with 1M). A post hoc analysis
that removes the pre-drop gap leans towards buffer dilution: the drop widened the Fixed - Sudden
gap by 120 points [58, 194] with 50k against 8 [-49, 67] with 1M (`tables/buffer_test.md`).

## Source work

| | |
|---|---|
| Source paper | A. Bhatt, D. Palenicek, B. Belousov, M. Argus, A. Amiranashvili, T. Brox and J. Peters, "CrossQ: Batch normalization in deep reinforcement learning for greater sample efficiency and simplicity," ICLR 2024 |
| Source code | https://github.com/adityab/CrossQ at commit `a318a266679bec3f9d93c44e029860a6da077c89` (the version this project started from) |
| Built on | Stable-Baselines3 2.1.0 and the copy of SBX (its JAX version) inside the CrossQ repository, Gymnasium 0.29.1, JAX 0.4.19 |
| Simulator | MyoSuite 2.8.4 (`myoFatiHandReachRandom-v0`), MuJoCo 3.1.2 |

## What is inherited and what is ours

| Part | Origin | Where |
|---|---|---|
| CrossQ and SAC implementations, training loop | Authors' code, cloned at the commit above, not copied here | `train.py` and `sbx/` of the CrossQ repository |
| Edits to the authors' `train.py` | **Ours**, five edits: import the fatigue wrapper, read the number of evaluation episodes from a variable (10 instead of 1), optionally test the final policy at fixed fatigue levels (Amendment 4), read the replay-buffer size from a variable (`BUFFER_SIZE`, default 1M as in the original, Amendment 5), and optionally add our value-estimate check (`VALUE_EVAL`, Amendment 6, `src/value_estimates.py`). Nothing else in the authors' code is changed | `patches/crossq_coursework.patch` |
| Hand Reach task and MyoSuite's fatigue model | MyoSuite | installed package |
| Fatigue schedule over training | **Ours** | `src/fatigue_drift.py` |
| Final-policy fatigue sweep | **Ours** | `src/fatigue_sweep.py` |
| Experiment configurations, run scripts, analysis, figures, tables, tests | **Ours** | `configs/`, `scripts/`, `figures/`, `tables/`, `tests/` |
| Pre-registration and amendments | **Ours** | `HYPOTHESIS.md` |

## Repository layout

```
README.md                   this file
HOW_TO_RUN.md               detailed run instructions and the content of each run folder
HYPOTHESIS.md               pre-registered hypotheses, metrics, decision rules, Amendments 1-6, batch table
THIRD_PARTY_LICENCES.md     licences of CrossQ, MyoSuite and other packages
environment/                exact package versions of both environments, Kaggle setup script
patches/                    our five edits to the authors' train.py
src/                        fatigue schedule wrapper, final-policy sweep
configs/repro/              Walker2d reproduction (authors' code, unmodified)
configs/pilot/              single-seed pilots (Hand Reach design pilot, LayerNorm, no batch norm)
configs/main/               main experiment (CrossQ and SAC x No fatigue, Fixed, Drift, Sudden)
configs/bridge/             Walker2d reproduction settings in the MyoSuite software setup
configs/sweep/              Amendment 4: final-policy sweep over fatigue levels
configs/buffer/             Amendment 5: Fixed and Sudden with a 50k replay buffer
configs/value/              Amendment 6: Fixed, Sudden and Drift with the value-estimate check
scripts/                    run_experiment.sh, run_batch.sh, analysis and figure scripts
tests/                      unit tests of the fatigue schedule (12 checks)
results/raw/                one folder per run (78 runs), the raw data behind every number
results/run_log.md          one row per run (config, seed, exit code, minutes)
results/pilot_elbow/        elbow-task pilots that led to choosing Hand Reach (own README)
results/random/             random-policy reference returns
results/*.csv               built-in fatigue measurement, activation saturation probe
figures/, tables/           generated by the scripts from results/raw/
notes/run_notes.md          chronology of all batches, Kaggle notebooks, what did not work
```

## Installation

**You need** Linux, an NVIDIA GPU with a CUDA 12 driver (all results were produced on an NVIDIA
Tesla T4, driver 580), `git`, and `uv` (`pip install uv`). Python 3.11.5 is installed by `uv`.
The pinned JAX build is GPU-only; for a CPU-only check, see "Quick check" below. On Kaggle
(Internet on, accelerator "GPU T4 x2"), `bash kit/environment/setup_kaggle.sh` run from
`/kaggle/working` after step 1 does steps 1 and 2 for you.

```bash
mkdir work && cd work        # everything below lives in this folder

# 1. this repository (as kit/) and the authors' code at the commit we built from, with our patch
git clone https://github.com/emilygan0901/crossq-muscle-fatigue.git kit
git clone https://github.com/adityab/CrossQ.git CrossQ-dev
(cd CrossQ-dev && git checkout a318a266679bec3f9d93c44e029860a6da077c89 \
   && git apply ../kit/patches/crossq_coursework.patch)

# 2. the MyoSuite environment, with the exact versions used
uv venv --python 3.11.5 env-dev
grep -v '^-e \|^#' kit/environment/requirements-myosuite.txt > req_dev.txt
uv pip install --python env-dev/bin/python --no-deps -r req_dev.txt \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
uv pip install --python env-dev/bin/python --no-deps -e CrossQ-dev
uv pip install --python env-dev/bin/python --no-deps --reinstall \
  nvidia-cusolver-cu12==11.7.5.82 nvidia-cudnn-cu12==8.9.7.29   # see note below

# 3. check: should print a CUDA device and MuJoCo 3.1.2
env-dev/bin/python -c "import jax, mujoco, myosuite; print(jax.devices(), mujoco.__version__)"

# 4. tell the scripts where the code and Python are (the defaults are Kaggle's /kaggle/working)
export CODE_DIR_DEV=$PWD/CrossQ-dev PYTHON_DEV=$PWD/env-dev/bin/python
```

The reinstall in step 2 is needed because torch 2.0.1, pulled in by MyoSuite, overwrites CUDA 12
libraries that JAX needs.

**Only for the Walker2d reproduction**, a second environment with the authors' own pins and their
code without our patch:

```bash
git clone https://github.com/adityab/CrossQ.git CrossQ-baseline
(cd CrossQ-baseline && git checkout a318a266679bec3f9d93c44e029860a6da077c89)
uv venv --python 3.11.5 env-repro
grep -v '^-e \|^#' kit/environment/requirements-reproduction.txt > req_repro.txt
uv pip install --python env-repro/bin/python --no-deps -r req_repro.txt \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
uv pip install --python env-repro/bin/python --no-deps -e CrossQ-baseline
export CODE_DIR_REPRO=$PWD/CrossQ-baseline PYTHON_REPRO=$PWD/env-repro/bin/python
```

**Quick check (CPU, about 10 min).** To check the installation without a GPU, install CPU JAX in
place of the CUDA build (`uv pip install --python env-dev/bin/python --no-deps jaxlib==0.4.19`),
then run a shortened copy of a config. This trains for 1,000 updates only and is not a result:

```bash
cd kit
sed 's/^TOTAL_STEPS=.*/TOTAL_STEPS=6000/' configs/main/handreach_crossq_fixed.cfg > /tmp/smoke.cfg
JAX_PLATFORMS=cpu RESULTS_ROOT=$PWD/smoke/raw scripts/run_experiment.sh /tmp/smoke.cfg 11 0
# expected last line: [done] ...: exit 0, ... min, results saved
```

## Data and environment setup

There is no external dataset. All data are generated by simulation: the task is MyoSuite's Hand
Reach model, installed with the `myosuite` package, and the fatigue schedule is applied by our
wrapper `src/fatigue_drift.py`. Importing it registers the environment
`myoFatiHandReachRandomDrift-v0`, whose schedule is set by environment variables in each config
(`FATIGUE_FIXED`, `FATIGUE_MAX`, `FATIGUE_RAMP_START`, `FATIGUE_RAMP_STEPS`; see `HOW_TO_RUN.md`).

Every raw result is in this repository, so nothing needs to be downloaded: `results/raw/` holds one
folder per run (78 runs, about 74 MB), including the evaluation data, training logs, exact package
lists and the applied patch, and the saved actors of the Amendment 4 runs. The repository is
public at https://github.com/emilygan0901/crossq-muscle-fatigue.

## Environment

All GPU runs used Kaggle sessions with 2x NVIDIA T4, Python 3.11.5, JAX 0.4.19 (CUDA 12).
There are two environments, and every run folder records its own exact package list
(`packages.txt`):

| Environment | Used for | Key versions | File |
|---|---|---|---|
| `env-repro` | Walker2d reproduction | authors' pins: MuJoCo 2.3.7, gymnasium 0.29.1, torch 2.1.2, plus cuDNN 8.9.7.29 | `environment/requirements-reproduction.txt` |
| `env-dev` | all MyoSuite runs and the bridge runs | MyoSuite 2.8.4, MuJoCo 3.1.2, gymnasium 0.29.1, torch 2.0.1 | `environment/requirements-myosuite.txt` |

The core packages (JAX, jaxlib, MuJoCo, MyoSuite, torch, gymnasium, Flax, Optax,
Stable-Baselines3, NumPy, cuDNN, cuSOLVER) are identical in every run of each environment. A few
unpinned utility packages (for example cmake, filelock) differ by a patch version between Kaggle
sessions.

To rebuild `env-dev` and the patched CrossQ code on Kaggle (Internet on, GPU T4 x2):

```bash
cd /kaggle/working && bash kit/environment/setup_kaggle.sh   # after cloning this repo as kit/
```

`HOW_TO_RUN.md` describes both environments and the Kaggle setup in more detail.

## Reproducing the experiments

Run every command from inside `kit/`, after the `export` lines of the installation.

- One run: `scripts/run_experiment.sh <config> <seed> <gpu index>`.
- Several runs spread over the GPUs, one at a time per GPU: `PER_GPU=1 scripts/run_batch.sh <config>:<seed> ...`.

Each run writes one folder (config copy, exact command, versions, GPU, log and `evaluations.npz`)
and appends a row to a run log. **Write your runs to a new folder**, because `results/raw/` already
holds our 78 runs and the analysis would then find two runs for the same condition and seed. Set
`RESULTS_ROOT` for both commands, for example `export RESULTS_ROOT=$PWD/myresults/raw`, and later
analyse `myresults` instead of `results` (next section).

| Experiment | Configs | Seeds | Runs | GPU-hours |
|---|---|---|---|---|
| Walker2d reproduction | `configs/repro/walker2d_{crossq,sac}.cfg` | 1-5 | 10 | 16.9 |
| Hand Reach design pilot | `configs/pilot/handreach_{crossq,sac}_{nofatigue,drift}.cfg` | 1 | 4 | 8.8 |
| Main, CrossQ | `configs/main/handreach_crossq_{nofatigue,fixed,drift}.cfg` | 11-18 | 24 | 55.2 |
| Main, CrossQ Sudden | `configs/main/handreach_crossq_sudden.cfg` | 11-15 | 5 | 12.5 |
| Main, SAC | `configs/main/handreach_sac_{nofatigue,fixed,drift}.cfg` | 11-15 | 15 | 21.1 |
| Variants without Batch Renormalization (pilots) | `configs/pilot/handreach_crossqln_nofatigue.cfg`, `handreach_crossqnobn_nofatigue.cfg` | 1 | 2 | 4.3 |
| Bridge (Walker2d in the MyoSuite setup) | `configs/bridge/walker2d_{crossq,sac}.cfg` | 1 | 2 | 2.7 |
| Amendment 4 sweep | `configs/sweep/handreach_crossq_{nofatigue,fixed}_sweep.cfg` | 11-13 | 6 | 13.7 |
| Amendment 5 buffer test | `configs/buffer/handreach_crossq_{fixed,sudden}_buf50k.cfg` | 11-15 | 10 | 22.5 |
| Amendment 6 value estimates (Batch 11, to run) | `configs/value/handreach_crossq_{fixed,sudden,drift}_value.cfg` | 11-13 | 9 | about 25 (estimate) |

Total: 78 runs, 157.5 GPU-hours (per-group times in `tables/settings_compute.md`). A main-experiment
CrossQ Hand Reach run takes 127-160 min on one T4 (the single-seed pilots up to 171 min), a SAC run
74-94 min, a Walker2d reproduction run 48-165 min, all on one NVIDIA Tesla T4 (Kaggle).

**Hyperparameters.** Each config sets every command-line flag of the authors' `train.py` in
`TRAIN_ARGS`, and the fatigue schedule in `ENV_VARS`. CrossQ and SAC use the authors' published
settings without tuning (summary in `tables/settings_compute.md` and Table IV of the paper).
Settings not passed as flags keep the defaults of the authors' code at commit `a318a26`:
batch 256, learning starts 5,000, buffer 1M (except Amendment 5), gamma 0.99, Adam beta2 0.999,
entropy coefficient tuned automatically from 1.0 towards a target entropy of -39 (minus the 39
action dimensions), policy log-std clipped to [-20, 2], one environment and one update per step.
For example, the main CrossQ Fixed config:

```
ENV_ID=myoFatiHandReachRandomDrift-v0   TOTAL_STEPS=500000
ENV_VARS="N_EVAL_EPISODES=10 FATIGUE_FIXED=0.5"
TRAIN_ARGS="-algo sac -critic_activation relu -lr 0.001 -utd 1 -policy_delay 3 -adam_b1 0.5
            -crossq_style 1 -bn 1 -ln 0 -n_critics 2 -n_neurons 2048 -bn_mode brn_actor
            -bn_momentum 0.99 -eval_qbias 0"
```

(`-algo sac` with `-crossq_style 1 -bn 1` is how the authors' code selects CrossQ.)

The complete set, as run (one line per experiment, with all seeds):

```bash
export RESULTS_ROOT=$PWD/myresults/raw
seeds() { for s in "$@"; do for c in $CONFIGS; do echo "$c:$s"; done; done; }

# Walker2d reproduction (baseline paper result), needs the env-repro environment
CONFIGS="configs/repro/walker2d_crossq.cfg configs/repro/walker2d_sac.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 1 2 3 4 5)

# baseline on Hand Reach: SAC under No fatigue, Fixed and Drift
CONFIGS="configs/main/handreach_sac_nofatigue.cfg configs/main/handreach_sac_fixed.cfg configs/main/handreach_sac_drift.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13 14 15)

# proposed experiment: CrossQ under the four conditions
CONFIGS="configs/main/handreach_crossq_nofatigue.cfg configs/main/handreach_crossq_fixed.cfg configs/main/handreach_crossq_drift.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13 14 15 16 17 18)
CONFIGS="configs/main/handreach_crossq_sudden.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13 14 15)

# Amendment 4 (final-policy sweep) and Amendment 5 (50k replay buffer)
CONFIGS="configs/sweep/handreach_crossq_nofatigue_sweep.cfg configs/sweep/handreach_crossq_fixed_sweep.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13)
CONFIGS="configs/buffer/handreach_crossq_fixed_buf50k.cfg configs/buffer/handreach_crossq_sudden_buf50k.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13 14 15)

# Amendment 6: critic's value estimates against true returns
CONFIGS="configs/value/handreach_crossq_fixed_value.cfg configs/value/handreach_crossq_sudden_value.cfg configs/value/handreach_crossq_drift_value.cfg"
PER_GPU=1 scripts/run_batch.sh $(seeds 11 12 13)
```

The pilots and bridge runs use `configs/pilot/` and `configs/bridge/` with seed 1 in the same way.
With two T4 GPUs the whole set takes about 80 hours of wall-clock time, so we ran it in Kaggle
sessions of up to 12 hours. Kaggle stops a session after 12 hours, so split long lists into
several calls. Because GPU computation is not bit-for-bit deterministic, rerun curves will not
match ours exactly, but they should fall within the reported intervals.

The exact batches as run, session by session, are in `HOW_TO_RUN.md` and `notes/run_notes.md`.

## Reproducing the figures and tables

Every figure and every data table is generated by a script. Data-derived figures and tables are
computed from the committed raw results in `results/raw/`. Figs. 1 and 2 are conceptual and are
drawn by their scripts directly from the schedules and equations, with no run data, and Tables I-III
are written from the literature and this README. Run from inside `kit/` with the
MyoSuite environment's Python (`$PYTHON_DEV`, or any Python with numpy, scipy and matplotlib). The
argument is the results folder: `results` for our runs, or `myresults` for your own. Running all
the scripts on `results` reproduces every table in `tables/` exactly. This was checked from a
fresh clone with `figures/` and `tables/` deleted first: all scripts recreated their folders and
files, every table matched byte for byte, and Figs. 3-9 matched the paper's figures.
Figs. 1 and 2 need a LaTeX installation with TikZ, pgfplots and txfonts.

```bash
python scripts/analyze_repro.py results           # Fig. 3, reproduction tables
python scripts/analyze_main.py results            # Figs. 4-7, Tables IV-VI, sudden-drop windows
python scripts/analyze_h1.py results              # H1 with minimum detectable effect
python scripts/analyze_ramp.py results            # secondary measure (dip during the ramp)
python scripts/analyze_bridge.py results          # bridge runs vs reproduction
python scripts/analyze_sudden_windows.py results  # paired CIs around the sudden drop
python scripts/analyze_variation.py results       # run-to-run variation of identical runs
python scripts/analyze_sweep.py results           # Amendment 4 sweep tables
python scripts/analyze_buffer.py results          # Fig. 7, Amendment 5 table (needs the main runs too)
python scripts/analyze_values.py results          # value estimates vs true returns, Amendment 6 (after Batch 11)
CODE_DIR=/path/to/CrossQ-dev python scripts/analyze_activation.py results   # Section V-G (supplementary figure), muscle use of the saved policies (CPU, ~6 min)
python scripts/make_method_figure.py              # Fig. 1 (TikZ/pgfplots; needs pdflatex, pdftoppm, pdftocairo)
python scripts/make_critic_figure.py              # Fig. 2 (LaTeX; needs pdflatex, pdftoppm, pdftocairo)
PYTHONPATH=src python tests/test_fatigue_drift.py # unit tests of the fatigue schedule (MyoSuite env)
python scripts/check_builtin_fatigue.py results/builtin_fatigue.csv   # MyoSuite env
python scripts/check_activation_saturation.py     # MyoSuite env
```

| Paper item | File | Script |
|---|---|---|
| Fig. 1, method (a loop and environment, b buffer lag) | `figures/method_figure.*` | `make_method_figure.py` (panel b is computed from the schedules, not from runs) |
| Fig. 2, SAC and CrossQ critic updates | `figures/critic_update.*` | `make_critic_figure.py` (equations, no data) |
| Fig. 3, Walker2d reproduction | `figures/repro_walker2d.*`, `tables/repro_walker2d.md` | `analyze_repro.py` |
| Fig. 4, learning curves (CrossQ; both algorithms in `figures/main_curves.*`) | `figures/main_curves_column.*` | `analyze_main.py` |
| Fig. 5, pre-registered comparisons (paired estimation plot) | `figures/main_differences.*` | `analyze_main.py` |
| Fig. 6, penalty over training | `figures/penalty_time.*` | `analyze_main.py` |
| Supplementary (Section V-E), around the sudden drop | `figures/sudden_zoom.*`, `tables/sudden_crossq.md`, `tables/sudden_windows.md` | `analyze_main.py`, `analyze_sudden_windows.py` |
| Supplementary (Section V-G), final policies across fatigue levels | `figures/policy_sweep.*`, `tables/sweep_crossq.md`, `tables/activation_crossq.md` | `analyze_sweep.py`, `analyze_activation.py` (CPU replay of the saved policies) |
| Fig. 7, smaller replay buffer (Amendment 5) | `figures/buffer_curves.*`, `tables/buffer_test.md` | `analyze_buffer.py` |
| Table I, related work | (from the literature) | |
| Table II, three distribution shifts | (conceptual, no data) | |
| Table III, inherited vs own work | this README, `patches/` | |
| Table IV, hyperparameters and compute | `tables/settings_compute.md` | `analyze_main.py` |
| Table V, final performance | `tables/main_results.md`, `.csv` | `analyze_main.py` |
| Table VI, pre-registered comparisons | `tables/hypotheses.md`, `tables/h1_crossq.md` | `analyze_main.py`, `analyze_h1.py` |

Other figures in `figures/` are earlier or alternative versions not used in the final paper:
`schedules`, `main_curves`, `ramp_crossq` (`analyze_main.py`, `analyze_ramp.py`), `fatigue_sweep`
(`analyze_sweep.py`), `setup_figure` (`make_setup_figure.py`) and `setup_schematic`
(`make_schematic.py`).

### Where other numbers in the paper come from

| Number | Source |
|---|---|
| Built-in fatigue changes force by at most 1.7% within an episode | `results/builtin_fatigue.csv` |
| Random-policy returns (Walker2d 2.6, Hand Reach -49.3) | `results/random/*.txt` |
| Observed activation 0.92 without fatigue, 0.50 at fatigue 0.5 | `results/activation_saturation.csv` |
| Same-seed runs differ from 10k steps, by 62 points on average (SD 83), against 42 between seeds | `tables/run_to_run_variation.md` |
| Window comparisons and CIs around the drop (23.4, 1.7, 153.3, 31.7, 8.3, 15.7) | `tables/sudden_windows.md` |
| Minimum detectable effects (119, 76) and t-interval bounds (54, 89) | `tables/hypotheses.md` |
| Secondary measure (dip during the ramp) | `tables/ramp_crossq.md` |
| Bridge runs (5312, 3828) | `tables/bridge_walker2d.md` |
| Elbow-task ceiling | `results/pilot_elbow/README.md` |
| 78 runs, 157.5 GPU-hours | `tables/settings_compute.md` |
| Probability of improvement, 0.91 / 0.39 / 0.76 (Table VI) | `tables/hypotheses.md` |
| Table V: IQM with CI, worst and best seed | `tables/main_results.md`, `.csv` |
| Amendment 5: 2% vs 36% solved, -100.0, 188-point pre-drop gap, 120 vs 8 gap added, 111 [30, 212] | `tables/buffer_test.md` |
| Commanded drive, activation, muscles at capacity, final distance and steps to solve of the saved policies | `tables/activation_crossq.md` |

## Pre-registration

`HYPOTHESIS.md` was committed before any main run (7 Nov 2026) and fixes the hypotheses, the
primary metric (mean evaluation return over 400k-500k), the analysis (seed-paired differences,
95% bootstrap CI) and decision rules. Five dated amendments, each committed before the runs it
governs, record every change, and the batch table there lists the status of every planned batch.
The git history shows the order of amendments and results.

## Run records

Each folder in `results/raw/` holds the config used, `meta.txt` (command, code commit, GPU,
start and end time, exit code), `code.diff` (the applied patch), `packages.txt`, the full training
log and `evaluations.npz` (10 evaluation episodes every 5,000 steps, return and success). The
Amendment 4 runs also hold `fatigue_sweep.npz` and the trained actor (`final_actor.pkl`).

Every run executed is accounted for: the 78 runs in `results/raw/`, the three elbow-task pilots in
`results/pilot_elbow/`, and the 7 runs of a first Batch 4 attempt that crashed at start-up without a
GPU and were rerun unchanged (recorded in `HYPOTHESIS.md` and `notes/run_notes.md`).
`notes/run_notes.md` also lists what did not work and which Kaggle notebook ran each batch.

## Known limitations

- The design could detect only large effects: the minimum detectable effect of H1 (119 points) equals the whole cost of fatigue. Post hoc t-intervals exclude drift penalties above 54 and sudden penalties above 89 points, not smaller ones.
- SAC and both CrossQ variants without batch normalisation did not learn Hand Reach within 500k steps, so the role of batch normalisation was not isolated. Neither algorithm was tuned.
- One task (Hand Reach), whose distance-based reward needs little force, one training fatigue level (0.5), uniform replay with a 1M buffer that holds the whole run, and 500k steps per run.
- The one smaller buffer tested (50k, Amendment 5) impaired learning in both conditions, so the pre-registered test of buffer dilution is non-informative. The supporting analysis is post hoc and confounded with that decline.
- GPU computation is not deterministic: same-seed runs diverge after 10k steps, so pairing by seed reduced variance only slightly.
- The Amendment 4 final-policy tests and the CPU replay are exploratory and use three seeds per condition.
- What did not work (elbow task, built-in fatigue, LayerNorm pilot design flaw, failed Batch 4 start) is listed in `notes/run_notes.md`.

## Generative AI acknowledgement and collaboration

This project used Claude ([[model and version]]), published by Anthropic, accessed through the
Claude app at https://claude.ai. It ran as an agent with a code-execution workspace and used these
tools: web search and page fetching (literature), a GitHub connection (to read and commit to this
repository), and the Claude Docs connector (planning documents such as the experiment log). No
other plugins or MCP servers were used. The author chose the topic and research question, made the design
decisions (including the pre-registration and every amendment), ran every experiment on Kaggle,
and checked and approved all changes. The assistant helped to:

- plan the experiments and draft `HYPOTHESIS.md` and its amendments for the author to approve
- write and test code: the fatigue wrapper, the patch, configs, run and analysis scripts, tests
- analyse the raw results with scripts and draft figures and tables
- check literature and citations, and draft and edit text of the paper and these documents

The assistant worked in its own workspace and committed to this repository on the author's
behalf, so most commits show "Claude" as the git author and end with a `Claude-Session` line. Seven
early commits also carried a `Co-Authored-By` line. That line was dropped because an AI is not an
author of this work. The assistant also ran short CPU checks of the code, which are not results
(see `notes/run_notes.md`). One design flaw came from the assistant's setup of the LayerNorm pilot
(see `notes/run_notes.md`). Every reported number is computed by the scripts above from the raw
Kaggle runs.

The submitted work is my own, and every reported result comes from my own logged runs.

**Collaboration.** No collaboration with other students. [[edit if anyone helped]]

## Citation and licences

- CrossQ: A. Bhatt et al., "CrossQ: Batch normalization in deep reinforcement learning for greater
  sample efficiency and simplicity," ICLR 2024. Code: https://github.com/adityab/CrossQ (MIT), commit
  `a318a266679bec3f9d93c44e029860a6da077c89`.
- MyoSuite: V. Caggiano et al., "MyoSuite: A contact-rich simulation suite for musculoskeletal motor
  control," L4DC 2022. https://github.com/MyoHub/myosuite (Apache 2.0), version 2.8.4.
- MuJoCo: E. Todorov, T. Erez and Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS
  2012. https://github.com/google-deepmind/mujoco (Apache 2.0), versions 2.3.7 and 3.1.2.
- Stable-Baselines3: A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning
  implementations," JMLR 22(268), 2021. https://github.com/DLR-RM/stable-baselines3 (MIT), version
  2.1.0. SBX, its JAX version (https://github.com/araffin/sbx, MIT), is used through the copy inside
  the CrossQ repository.
- Gymnasium: M. Towers et al., "Gymnasium: A standardized interface for reinforcement learning
  environments," arXiv:2407.17032, 2024. https://github.com/Farama-Foundation/Gymnasium (MIT),
  version 0.29.1.
- JAX 0.4.19 (Apache 2.0), Flax 0.7.4 (Apache 2.0), Optax 0.1.7 (Apache 2.0).

Full licence notes for every reused package: `THIRD_PARTY_LICENCES.md`.
