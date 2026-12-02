# Pre-registered hypothesis and analysis plan

Committed **before** any main-experiment run (`configs/main/`). The commit date of this file is the
record that the hypothesis, metrics and decision rules were fixed in advance. Pilot runs
(`results/raw/pilot_*`, seed 1) informed the design and are not used in any reported analysis.

## Coursework task

Does a gradual loss of muscle strength during training (fatigue drift) hurt CrossQ more than a
constant, equally large loss, and is the effect specific to CrossQ compared with SAC?

**Motivation.** CrossQ (Bhatt et al., ICLR 2024) replaces SAC's target network with Batch
Renormalization, which normalises with statistics of the training data. Batch normalization in RL
is known to suffer when the data distribution shifts. With a replay buffer of 1M transitions (more
than the 500k a run produces), every training batch mixes transitions from all past fatigue levels,
so under drift the batch statistics describe a blend of old and new muscle states.

## Setup (fixed in advance)

| Item | Value |
|---|---|
| Task | `myoFatiHandReachRandomDrift-v0` (MyoSuite Hand Reach, 39 muscles; `src/fatigue_drift.py`) |
| Algorithms | SAC and CrossQ, authors' settings (`configs/main/`), code commit a318a26 + `patches/crossq_coursework.patch` |
| Budget | 500,000 environment steps per run, identical for every run |
| Conditions | **No fatigue** (level 0); **Fixed** (level 0.5 from the first step); **Drift** (0 to 0.5 linearly over steps 0-400k, held at 0.5 for 400k-500k) |
| Fatigue level 0.5 | 50% loss of maximal force capacity; upper end of the 30-50% loss reported for a 60-s maximal contraction of a hand muscle (Bigland-Ritchie et al., 1983) |
| Seeds | 11, 12, 13, 14, 15, the same seeds in every condition (paired design) |
| Evaluation | every 5,000 steps, 10 deterministic episodes, at the current training fatigue level |

## Hypotheses

**H1 (primary).** For CrossQ, mean evaluation return over the final 100k steps (steps 400k-500k,
where Fixed and Drift face the identical task at level 0.5) is lower under Drift than under Fixed.

**H2.** The Drift penalty (Fixed minus Drift, same metric) is larger for CrossQ than for SAC.

**H3 (mechanism).** Specified in an amendment to this file, committed before any mechanism run,
after a single-seed pilot of CrossQ with LayerNorm instead of Batch Renormalization (no batch
statistics). Momentum sweeps are not planned: BRN running statistics average over roughly 100
updates at the default momentum, far shorter than the 400k-step drift.

## Metrics

- **Primary:** mean evaluation return over the 20 evaluations (200 episodes) between 400k and 500k steps, per run.
- **Secondary:** solved rate over the same window; area under the learning curve (0-500k);
  the largest drop in return during the ramp (0-400k), relative to the Fixed run of the same seed.

## Analysis

- **H1:** per-seed paired difference d = Fixed - Drift (CrossQ). H1 is supported if the 95%
  bootstrap confidence interval of the mean of d (10,000 resamples of seeds) lies entirely above 0.
  If it lies entirely below 0, H1 is contradicted; otherwise the result is inconclusive.
- **H2:** per-seed difference-in-differences (Fixed - Drift for CrossQ) minus (Fixed - Drift for
  SAC), same bootstrap rule.
- Learning curves: mean and 95% bootstrap interval over seeds; IQM reported alongside the mean.
- Random-policy reference: `scripts/random_baseline.sh` at fatigue 0 and 0.5.

## Decision rules (fixed in advance)

1. **Fixed condition too hard.** If, after Batch 1, CrossQ under Fixed is not above the random
   policy's return in the final 100k steps for at least 2 of 3 seeds, the level is lowered to 0.4
   for **all** conditions and Batch 1 is rerun before any other main run. Recorded as an amendment.
2. **Adding seeds.** If, after seeds 11-15, the 95% interval for H1 includes 0, seeds 16-18 are
   added to **every** condition of the main experiment (SAC and CrossQ, all three conditions)
   before the mechanism experiment. No other rule adds runs.
3. **Failed runs.** A run that crashes is rerun with the same seed and config. Runs are never
   excluded or repeated because of their performance.
4. **No changes after seeing results.** Metrics, windows, thresholds and conditions above are not
   changed. Any necessary change is added as a dated amendment below, with its reason.

## Batches

| Batch | Runs | Status |
|---|---|---|
| 1 | CrossQ Fixed + Drift, seeds 11-13 (6 runs) | done 8 Nov (all exit 0, ~140 min each; rule 1 passed) |
| 2 | CrossQ Fixed + Drift seeds 14-15; CrossQ no fatigue seeds 11-12 (6 runs); plus pilot `configs/pilot/handreach_crossqln_nofatigue.cfg` (CrossQ with LayerNorm, seed 1) to decide H3 | done 8 Nov (all exit 0, 131-141 min each). H1 after seeds 11-15: inconclusive (`tables/h1_crossq.md`), so decision rule 2 applies |
| 3 | CrossQ no fatigue seeds 13-15; SAC Fixed + Drift + No fatigue seeds 11-12 (9 runs) | done 9 Nov (all exit 0; CrossQ 135-137 min, SAC 79-94 min) |
| 4 | CrossQ Sudden seeds 11-15; Walker2d bridge (MuJoCo 3.1.2 + patch), CrossQ and SAC seed 1 (7 runs) | done 14 Nov (all exit 0). A first attempt the same night started without a GPU; all 7 runs crashed at start-up and were rerun unchanged (rule 3). Run before the SAC seeds so that the sudden-weakening test is not delayed while the SAC decision is pending; order only, no change to conditions or analysis |
| 5 | CrossQ Fixed + Drift seeds 16-18 (rule 2); pilot of CrossQ without batch normalisation, seed 1 (7 runs) | done 14 Nov (all exit 0). Pilot FAILED the pre-registered rule (solved fraction 0.00 over 400k-500k, return 53; rule: at least 0.20) |
| 6 | CrossQ No fatigue seeds 16-18 (rule 2); SAC Fixed + Drift + No fatigue seeds 13-15 (12 runs) | done 15 Nov (all exit 0). All planned experiments complete |
| 7-8 | CrossQ without batch normalisation: Fixed, Drift, Sudden, seeds 11-15 (15 runs), only if the pilot passes | not run: pilot failed (Amendment 3); H6 and H7 not testable |
| 9 | Amendment 4 (exploratory): CrossQ No fatigue + Fixed with a final fatigue sweep, seeds 11-13 (6 runs, `configs/sweep/`) | done 22 Nov, all 6 runs completed (134-141 min each) |

Each batch is sized to finish within Kaggle's 12-hour session limit on 2x T4 (CrossQ about 171 min
and SAC about 90 min per Hand Reach run, measured in the pilot).

## Amendments

**Amendment 1 (7 Nov 2026, before any main-experiment run).** Drift also acts as an easy-to-hard
curriculum (full strength first), which may improve final performance and offset a
non-stationarity penalty. H1 is therefore a conservative test: support means the penalty outweighs
any curriculum benefit, while no difference or Drift > Fixed is reported as inconclusive about
non-stationarity, not as evidence against it. H2 and H3 compare conditions that receive the same
curriculum, so they remain interpretable either way. The largest drop in return during the ramp,
relative to the Fixed run of the same seed, is reported as the most direct sign of disruption.
Note on pairing: runs with the same seed share their initial network and first target; target
sequences diverge afterwards because episodes end at different times.

**Amendment 2 (9 Nov 2026, before any run of the Sudden condition and before any SAC run on Hand Reach).**

*Results that prompted it.* After seeds 11-15, H1 is inconclusive (`tables/h1_crossq.md`), so
decision rule 2 applies: seeds 16-18 are added to every condition of the main experiment (SAC and
CrossQ; No fatigue, Fixed, Drift). The pre-registered secondary metric shows no larger dip under
Drift than under Fixed during the ramp (`tables/ramp_crossq.md`).

*H3 is withdrawn.* The single-seed LayerNorm pilot (`configs/pilot/handreach_crossqln_nofatigue.cfg`)
did not learn the task (return 226, 0% solved, against about 585 for CrossQ with Batch
Renormalization). A variant that does not learn cannot show whether batch statistics matter, so the
pilot is reported as uninformative, as evidence neither for nor against a normalisation effect.

*New condition: Sudden.* Full strength (level 0) for steps 0-250k, then level 0.5 from step 250k to
500k (`configs/main/handreach_{crossq,sac}_sudden.cfg`; `FATIGUE_RAMP_START=250000
FATIGUE_RAMP_STEPS=1`). Same task, step budget (500k), evaluation protocol and hyperparameters as the
other conditions. Seeds 11-15 for both CrossQ and SAC, paired with the existing conditions. Rule 2
does not extend to this condition. A planned "fast" condition (ramp over 100k steps) and a
smaller-replay-buffer condition are not run, to keep compute within budget and headroom for reruns.
Both are named as future work.

**H4.** For CrossQ, mean evaluation return over the 100k steps after the change (the 20 evaluations
at 255k-350k, where both conditions are at level 0.5) is lower under Sudden than under Fixed. Same
paired bootstrap rule as H1 (d = Fixed - Sudden).

**H5.** The Sudden penalty (Fixed - Sudden, same window) is larger for CrossQ than for SAC
(per-seed difference-in-differences, same bootstrap rule). H2 and H5 together show whether any
effect of change is specific to CrossQ's batch-normalised design or general to off-policy RL.

*Secondary (Sudden).* The return at the first evaluation after the jump (255k) measures the
immediate cost of weaker muscles for a policy trained at full strength. Whether return then falls
further or recovers over 255k-350k shows whether learning itself is disrupted. The final window
(405k-500k) is also reported.

*Minimum detectable effect.* For every paired test (H1, H2, H4, H5), the smallest true mean
difference detectable with 80% power by a two-sided paired t-test at alpha = 0.05 is reported:
MDE = (t_{0.975,n-1} + t_{0.80,n-1}) x SD(d) / sqrt(n), using the observed SD of the per-seed
differences. A non-significant result is interpreted as "no effect larger than the MDE".

*Interpretation fixed in advance.* Sudden also trains at full strength first (curriculum), so, as in
Amendment 1, no difference means "no detectable penalty", not evidence against non-stationarity
effects. If CrossQ is unaffected by gradual drift but penalised by sudden change, the conclusion is
that its robustness depends on the rate of change. If neither condition harms it, CrossQ is reported
as robust to this kind of change in force capacity, within the stated MDE.

*Hyperparameters.* Neither algorithm is tuned for Hand Reach. Both use the authors' published
settings (`configs/main/`), so the tuning budget is equal (zero) for both.

*Compute.* About 87 GPU-hours remain (Kaggle, 2x T4), plus about 10 GPU-hours kept in reserve for
reruns of failed runs (rule 3). If the quota does not allow all runs before the end of December,
the Sudden condition is reduced to seeds 11-13 for both algorithms, and this is reported.

**Amendment 3 (14 Nov 2026, approved and committed before any run it describes).**

*Results that prompted it.* With seeds 11-15: H4 (Fixed - Sudden, 255k-350k) is inconclusive
(+31.7, 95% CI [-7.6, 65.0], MDE 76; `tables/hypotheses.md`). SAC with the authors' settings did not
learn Hand Reach within 500k steps (final return 94-126, no solved episodes, seeds 11-12), so H2 and H5
cannot separate the role of batch normalisation from a failure to learn.

*New comparison: CrossQ without batch normalisation (`crossqnobn`).* CrossQ's settings with Batch
Renormalization removed and SAC's target network restored (`-crossq_style 0 -bn 0`; tau = 0.005, no
joint forward pass; critic width 2048, policy delay 3, Adam beta1 0.5, learning rate 0.001 unchanged;
`configs/main/handreach_crossqnobn_*.cfg`). It differs from CrossQ only in its stabiliser (batch
statistics vs a target network). Command-line options only; no code change (checked with a short
CPU run on 14 Nov).

*Pilot and pass rule (fixed before the pilot runs).* One run without fatigue, seed 1
(`configs/pilot/handreach_crossqnobn_nofatigue.cfg`). The variant proceeds to the main runs only if
its mean solved fraction over the 20 evaluations after 400k steps is at least 0.20. If it fails, it is
reported like the LayerNorm pilot (no evidence either way) and no further variant is tried.

*Main runs if the pilot passes.* Fixed, Drift and Sudden, seeds 11-15, 500k steps, same evaluation
protocol. These are mechanism runs, so under decision rule 2 they start only after the rule-2 CrossQ
seeds (16-18) are complete. Rule 2 does not extend to this variant.

**H6.** The Drift penalty (Fixed - Drift, final 100k steps) is larger for CrossQ than for the
variant without batch normalisation (per-seed difference-in-differences, seeds 11-15, same bootstrap
rule as H1).

**H7.** The Sudden penalty (Fixed - Sudden, 255k-350k) is larger for CrossQ than for the variant
(same rule). H6 and H7 replace H2 and H5 as the tests of whether CrossQ's robustness depends on batch
normalisation. Each variant's own penalties and the MDE are reported alongside.

*SAC scope.* SAC seeds 13-15 (Fixed, Drift, No fatigue) are completed, as pre-registered. Decision
rule 2 is no longer applied to SAC (seeds 16-18), and SAC Sudden (H5) is not run: because SAC did not
learn the task, more SAC runs cannot make H2 or H5 interpretable. This decision rests on SAC's failure
to learn, not on the outcome of any hypothesis test. H2 and H5 are reported as not testable.

*Sudden stays at seeds 11-15.* As fixed in Amendment 2, rule 2 does not extend to Sudden. No seeds
are added after seeing H4.

*Order of batches.* Batch 4 (Sudden, bridge) ran before the SAC seeds so that the sudden-weakening
test was not delayed; this changed the order only. Planned: Batch 5 = CrossQ Fixed + Drift seeds
16-18 and the variant pilot; Batch 6 = CrossQ No fatigue seeds 16-18 and SAC seeds 13-15; Batches 7-8
= variant main runs (only if the pilot passes).

*Run-to-run variation (observation, no change to the analysis).* GPU computation is not bit-for-bit
deterministic. Same-seed runs are identical up to the first evaluation after learning starts (5,000
steps) and differ from 10,000 steps onwards: Sudden and No fatigue, identical conditions until 250k,
differed by 62 points on average over 200k-250k (SD 83 across seeds, larger than the between-seed SD
of 42). Seed pairing therefore reduces variance little. The paired analysis is kept as registered.

*LayerNorm pilot (correction of interpretation).* `-crossq_style 1` sets tau = 1 in `train.py`, so
the LayerNorm pilot ran without a target network as well as without batch normalisation. Its failure
most likely reflects the missing stabiliser and gives no evidence about LayerNorm itself.

*Exploratory analyses (not hypothesis tests).* The extra drop of Sudden below Fixed after the jump,
relative to the gap before it, and the comparison of each condition before and after the jump
(`tables/sudden_crossq.md`) are reported as exploratory.

*Compute.* Remaining: about 18 Kaggle hours of required runs (Batches 5-6), plus about 2.5 hours for
the pilot and about 17.5 for the variant's main runs if it passes. A margin of 25% is kept for reruns.

**Amendment 4 (21 Nov 2026, exploratory, written before any run it describes).**

*Why.* The main design cannot separate the physical cost of weaker muscles from any cost of having
learned under different dynamics, because Sudden and Fixed differ in their whole training history at
the drop (the history confound). The single evaluation at 255k suggested the loss is physical. This
amendment tests that more directly by evaluating trained policies at fixed fatigue levels.

*Runs (Batch 9).* CrossQ No fatigue and CrossQ Fixed, seeds 11-13, with the main experiment's settings
(500k steps, 10 evaluation episodes every 5,000 steps). After training, the final policy is run
deterministically for 50 episodes at each fatigue level 0, 0.2, 0.4, 0.5, 0.6 and 0.8, with the same evaluation-
environment seed at every level so that every level sees the same targets (`src/fatigue_sweep.py`,
called from a third edit to `train.py` in `patches/crossq_coursework.patch`, active only when
`FATIGUE_SWEEP` is set). The trained model is also saved. Configs: `configs/sweep/`. These runs are
new runs, not reruns, and are not pooled with the main experiment.

*Quantities (fixed now, all exploratory, reported with 95% bootstrap CIs and t-intervals over the 3
seeds, no verdicts).*
- E1, physical cost. Return of No-fatigue-trained policies against test fatigue level.
- E2, effect of training under weakness, at the test level it was trained at. At test level 0.5,
  Fixed-trained minus No-fatigue-trained return, paired by seed.
- E3, cost of training under weakness at full strength. At test level 0, No-fatigue-trained minus
  Fixed-trained return, paired by seed.
- E4, collapse level. For each training condition, the lowest test level at which the mean solved
  fraction falls below half of its value at level 0 (descriptive).

*Prediction (stated before the runs).* From the 255k observation, E2 is small compared with the
119-point cost of fatigue, and E1 falls with test level, more steeply above 0.5. With 3 seeds the
estimates are imprecise, so the results are reported as exploratory evidence only.

*Compute.* 6 CrossQ runs at about 140-160 min each, two at a time on 2x T4, plus about 10 min per run
for the sweep, so about 8 hours in one Kaggle session (about 16 GPU-hours).

*Post hoc addition (25 Nov 2026, after the Batch 9 results).* The saved actors of the six Amendment 4
runs were replayed on a CPU at the same levels, seeds and number of episodes as the GPU sweep, recording
commanded drive, actual activation, muscles at capacity, final distance and time to solve
(`scripts/analyze_activation.py`, `tables/activation_crossq.md`). This analysis was not specified
before the runs and is reported as exploratory. It uses no new training runs.


**Amendment 5 (30 Nov 2026, exploratory, written before any run it describes).**

*Why.* The main experiment found no detectable penalty for changing strength over constant weakness.
One proposed explanation is buffer dilution. CrossQ keeps every transition of the run in a 1M replay
buffer and samples it uniformly, so after the sudden drop at 250k most of each batch still comes from
full-strength experience, and any change in the dynamics enters the critic's targets only slowly. A
small buffer removes that protection. If dilution is what hides a penalty, Sudden should fall further
behind Fixed when the buffer is small.

*Runs (Batch 10).* CrossQ Fixed and CrossQ Sudden, seeds 11-15, with the main experiment's settings
except a replay buffer of 50,000 transitions (configs `configs/buffer/`). The buffer size is read from
`BUFFER_SIZE` by a fourth edit to `train.py` in `patches/crossq_coursework.patch` (default 1M, so
every earlier run is unchanged). With 50k, the buffer holds only post-drop data from step 300k on.
These are new runs, not pooled with the main experiment. They are compared with the main 1M runs of
the same seeds (main CrossQ Fixed and Sudden, seeds 11-15).

*Quantities (fixed now, all reported with 95% bootstrap CIs and t-intervals over the 5 seed pairs,
and the MDE).* Window W = the 20 evaluations at 255k-350k (the Sudden window of the main analysis).
- B1, primary. Difference in differences, per seed:
  (Fixed_50k − Sudden_50k) − (Fixed_1M − Sudden_1M), mean return over W.
- B2. Penalty with the small buffer, Fixed_50k − Sudden_50k over W.
- B3. Immediate drop, the same two differences at the first evaluation after 250k (255k).
- B4. Final window (400k-500k), Fixed_50k − Sudden_50k and Fixed_50k − Fixed_1M.
- B5. Cost of the small buffer without change, Fixed_50k − Fixed_1M over W (descriptive).

*Prediction (stated before the runs).* If buffer dilution protects CrossQ, B1 > 0, i.e. the penalty
for the sudden change is larger with the small buffer. If dilution plays no role, B1 is close to 0.

*Decision rule.* B1 counts as support for dilution if the lower end of its 95% bootstrap CI is above
0. If the CI includes 0, the result is reported as no evidence for dilution at this sensitivity,
with its MDE, not as evidence against it. Expected sensitivity: B1 is a difference of two
penalties, so if the 50k runs are as noisy as the main runs its MDE will be roughly 1.4 times the
76-point MDE of the main Sudden comparison, about 100 points. A smaller extra penalty can be missed.

*Validity check.* If CrossQ Fixed with the 50k buffer solves fewer than 20% of evaluation episodes
over the final window (mean over seeds), the small buffer has broken learning itself, and the test is
reported as non-informative.

*Compute.* 10 CrossQ runs at about 130-160 min each, two at a time on 2x T4, in two Kaggle sessions
(6 runs, then 4 runs), about 25 GPU-hours. A margin of one session is kept for reruns.

**Amendment 5 outcome (1 Dec 2026, recorded after the runs).** All ten runs completed (same code commit,
GPU and driver as the main runs. Package lists differ only in cmake and flatten-dict). The validity
check failed. CrossQ Fixed with the 50k buffer solved 2% of final-window episodes, and both 50k
conditions declined after about 350k steps. Under the rule above the test is non-informative. B1 was
−100.0 [−116.5, −79.7], but it is not interpretable, because with the small buffer Sudden was already
188 points above Fixed before the drop, which this amendment did not anticipate. A post hoc analysis
that removes the pre-drop gap is reported separately in `tables/buffer_test.md` and labelled as such.

**Amendment 6 (2 Dec 2026, exploratory, written before any run it describes).**

*Why.* The main experiment measured returns only. Whether CrossQ's critic tracks the body's change is
the mechanism behind every proposed explanation (stale Batch Renormalization statistics, buffer
dilution), and it can be measured directly, as in the value-estimate figures of TD3 and REDQ (Lab 8,
Fig. 7). If the critic keeps estimating full-strength returns after the sudden drop, its estimate
should lie above the true return for a while.

*Runs (Batch 11).* CrossQ Fixed, Sudden and Drift, seeds 11-13, with the main experiment's settings
plus a value check (`configs/value/`, `VALUE_EVAL=1`). New runs, not pooled with the main runs.
The check is added by a fifth edit to `train.py` (only when `VALUE_EVAL` is set) and our module
`src/value_estimates.py`. It saves and restores the policy's random keys, so it does not change the
training randomness. Every 10k steps it resets a separate evaluation environment 10 times at the
current training fatigue level and records, at the first state, the critic's estimate Q(s0, a0)
(mean over the two critics, Batch Renormalization in evaluation mode) and the true soft discounted
return of the policy from that state (gamma 0.99, rolled out with sampled actions past the 100-step
time limit to 500 steps or a terminal state, because the critic bootstraps through the time limit).

*Quantities (fixed now).* Estimation error e = Q(s0, a0) - G_soft, averaged over the 10 episodes of
a check, per seed.
- V1, primary. Change in e after the sudden drop, relative to Fixed: for each seed,
  [mean e over 260k-300k - mean e over 210k-250k] for Sudden minus the same for Fixed.
- V2. Error during the drift ramp relative to Fixed: mean e over 100k-400k, Drift minus Fixed.
- V3. Final error, 410k-500k, for each condition (descriptive).

*Prediction.* If the critic lags behind the change in strength, V1 > 0 (overestimation after the
drop) and V2 > 0. If it tracks the change, both are close to 0.

*Decision rule.* With 3 seeds this is exploratory. V1 and V2 are reported with the mean, the
per-seed values and the 95% t-interval. A lag is called consistent across seeds only if all three
seeds have the same sign. No verdict on H1-H7 depends on these runs.

*Compute.* 9 runs of about 2.5-3 h on one T4 each (the check adds an estimated 10-15 min per run: up to 5,000 extra environment steps per check),
about 25 GPU-hours, in two Kaggle sessions (6 runs, then 3 runs).
