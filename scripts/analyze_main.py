"""Main-experiment figures and tables (Hand Reach). Re-run whenever new runs are added.

    python scripts/analyze_main.py results

Writes
  figures/schedules.*         fatigue level against training steps for each condition
  figures/main_curves.*       learning curves, CrossQ and SAC, mean and 95% bootstrap band over seeds
  figures/main_differences.*  per-seed paired differences, mean, 95% CI and minimum detectable effect
  tables/main_results.md/.csv final return, solved fraction, AUC per algorithm and condition
  tables/hypotheses.md        every pre-registered comparison: estimate, CI, MDE, verdict
  tables/settings_compute.md  settings, software versions, hardware and compute per group of runs

Definitions (HYPOTHESIS.md): final window = 20 evaluations after 400k steps; Sudden window = 20
evaluations at 255k-350k; AUC = mean evaluation return over all evaluations (0-500k), i.e. area
under the learning curve divided by its length. Intervals: 95% bootstrap over seeds (10,000
resamples, RNG seed 0). MDE: smallest true mean difference detectable with 80% power by a two-sided
paired t-test at alpha 0.05, from the observed SD of the per-seed differences.
"""
import csv
import glob
import os
import re
import sys

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
ALGOS = [("crossq", "CrossQ"), ("sac", "SAC")]
CONDS = [("nofatigue", "No fatigue", "#1baf7a"), ("fixed", "Fixed 0.5", "#2a78d6"),
         ("drift", "Drift 0 to 0.5", "#eb6834"), ("sudden", "Sudden at 250k", "#c4489c")]   # palette passes all-pairs CVD and normal-vision checks
LABEL = {c: l for c, l, _ in CONDS}
COLOR = {c: k for c, _, k in CONDS}
FINAL, SUDDEN = (400_000, 500_000), (250_000, 350_000)
INK, MUTED, GRID = "#2b2a28", "#6b6a66", "#e4e3df"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)


# ---------------------------------------------------------------- data
def load():
    runs = {}
    for f in glob.glob(os.path.join(ROOT, "raw", "main_handreach_*_seed*_*", "evaluations.npz")):
        run = os.path.basename(os.path.dirname(f))
        m = re.match(r"main_handreach_(\w+?)_(\w+?)_seed(\d+)_", run)
        algo, cond, seed = m.group(1), m.group(2), int(m.group(3))
        d = np.load(f)
        runs[(algo, cond, seed)] = dict(t=d["timesteps"], r=d["results"].mean(1),
                                        s=d["successes"].mean(1), dir=os.path.dirname(f))
    return runs


def window(run, w, key="r"):
    m = (run["t"] > w[0]) & (run["t"] <= w[1])
    return run[key][m].mean()


def boot_ci(x, n=10_000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def iqm(x):
    x = np.sort(np.asarray(x, float))
    k = int(np.floor(0.25 * len(x)))
    return x[k:len(x) - k].mean() if len(x) >= 4 else x.mean()


def boot_ci_stat(x, stat, n=10_000):
    """95% percentile bootstrap CI of any statistic over seeds (same resampling and RNG seed as boot_ci)."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    b = np.random.default_rng(0).choice(x, (n, len(x)))
    return tuple(np.percentile([stat(r) for r in b], [2.5, 97.5]))


def prob_better(a, b):
    """Probability of improvement (Agarwal et al., 2021): the chance that a run of a scores higher than a
    run of b, comparing every run of a with every run of b, a tie counting a half."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def poi_ci(a, b, n=10_000):
    """Probability of improvement and its 95% bootstrap CI (runs of each side resampled with replacement)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    bs = [prob_better(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n)]
    return prob_better(a, b), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


NOT_TESTABLE = "not testable: SAC did not learn the task (Amendment 3)"


def mde(d):
    n = len(d)
    if n < 3:
        return np.nan
    return (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * np.std(d, ddof=1) / np.sqrt(n)


def seeds(runs, algo, cond):
    return sorted(s for (a, c, s) in runs if a == algo and c == cond)


runs = load()
random_ref = {}
for lvl in ("0", "0.5"):
    f = os.path.join(ROOT, "random", f"myoFatiHandReachRandomDrift-v0_fatigue{lvl}.npz")
    if os.path.exists(f):
        random_ref[lvl] = float(np.load(f)["returns"].mean())


def fmt(m, ci, nd=0):
    if np.isnan(ci[0]):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


# ---------------------------------------------------------------- Table 1: results
rows, md = [], ["| Algorithm | Condition | Seeds | Final return | SD | IQM | Worst seed | Best seed | Solved fraction | AUC (mean return 0-500k) |",
                "|---|---|---|---|---|---|---|---|---|---|"]
for a, al in ALGOS:
    for c, cl, _ in CONDS:
        ss = seeds(runs, a, c)
        if not ss:
            continue
        fin = [window(runs[(a, c, s)], FINAL) for s in ss]
        sol = [window(runs[(a, c, s)], FINAL, "s") for s in ss]
        auc = [runs[(a, c, s)]["r"].mean() for s in ss]
        rows.append(dict(algorithm=al, condition=cl, n=len(ss), seeds=" ".join(map(str, ss)),
                         final_mean=np.mean(fin), final_lo=boot_ci(fin)[0], final_hi=boot_ci(fin)[1],
                         final_sd=np.std(fin, ddof=1), final_iqm=iqm(fin), final_iqm_lo=boot_ci_stat(fin, iqm)[0],
                         final_iqm_hi=boot_ci_stat(fin, iqm)[1], final_worst=min(fin), final_best=max(fin),
                         solved_mean=np.mean(sol), solved_lo=boot_ci(sol)[0],
                         solved_hi=boot_ci(sol)[1], auc_mean=np.mean(auc), auc_lo=boot_ci(auc)[0],
                         auc_hi=boot_ci(auc)[1]))
        md.append(f"| {al} | {cl} | {len(ss)} | {fmt(np.mean(fin), boot_ci(fin))} | {np.std(fin, ddof=1):.0f} | "
                  f"{fmt(iqm(fin), boot_ci_stat(fin, iqm))} | {min(fin):.0f} | {max(fin):.0f} | "
                  f"{fmt(np.mean(sol), boot_ci(sol), 2)} | {fmt(np.mean(auc), boot_ci(auc))} |")
md.append("\nMean [95% bootstrap CI over seeds]; no CI with fewer than 3 seeds. Final = 20 evaluations "
          "(200 episodes) after 400k steps. SD = standard deviation over seeds. IQM = interquartile mean over seeds "
          "(equals the mean below 4 seeds), with its 95% bootstrap CI. Worst and best seed = lowest and highest "
          "final return of a single seed. Solved = fraction of evaluation episodes that MyoSuite marks 'solved' "
          "at the end. AUC = mean return over all evaluations, 0-500k.")
if random_ref:
    md.append("Random policy: " + ", ".join(f"{v:.1f} at fatigue {k}" for k, v in random_ref.items()) + ".")
open("tables/main_results.md", "w").write("\n".join(md) + "\n")
with open("tables/main_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


# ---------------------------------------------------------------- Table 2: hypotheses
def paired(algo, a_cond, b_cond, win):
    ss = sorted(set(seeds(runs, algo, a_cond)) & set(seeds(runs, algo, b_cond)))
    d = np.array([window(runs[(algo, a_cond, s)], win) - window(runs[(algo, b_cond, s)], win) for s in ss])
    return ss, d


def verdict(ci, n):
    if n < 3:
        return "too few seeds"
    return "supported" if ci[0] > 0 else "contradicted" if ci[1] < 0 else "inconclusive"


CONTRASTS = [  # (id, label, algo, a, b, window)
    ("Check", "Cost of fatigue (No fatigue - Fixed)", "crossq", "nofatigue", "fixed", FINAL),
    ("H1", "Drift penalty (Fixed - Drift)", "crossq", "fixed", "drift", FINAL),
    ("H4", "Sudden penalty (Fixed - Sudden, 255k-350k)", "crossq", "fixed", "sudden", SUDDEN),
    ("Check", "Cost of fatigue (No fatigue - Fixed)", "sac", "nofatigue", "fixed", FINAL),
    ("H2 part", "Drift penalty (Fixed - Drift)", "sac", "fixed", "drift", FINAL),
    ("H5 part", "Sudden penalty (Fixed - Sudden, 255k-350k)", "sac", "fixed", "sudden", SUDDEN),
]
hyp = ["| Test | Algorithm | Comparison | Seeds | Mean difference [95% bootstrap CI] | 95% t-interval | MDE | P(first > second) [95% CI] | Verdict |",
       "|---|---|---|---|---|---|---|---|---|"]
diffs = {}
for hid, lab, algo, ca, cb, win in CONTRASTS:
    ss, d = paired(algo, ca, cb, win)
    if not len(d):
        continue
    ci = boot_ci(d)
    diffs[(algo, lab)] = (ss, d, ci, mde(d))
    md_ = f"{mde(d):.0f}" if len(d) >= 3 else "-"
    v = "check (not a hypothesis)" if hid == "Check" else (NOT_TESTABLE if algo == "sac" else verdict(ci, len(d)))
    tc = t_ci(d)
    tci = "-" if np.isnan(tc[0]) else f"[{tc[0]:.1f}, {tc[1]:.1f}]"
    A_ = [window(runs[(algo, ca, s)], win) for s in ss]
    B_ = [window(runs[(algo, cb, s)], win) for s in ss]
    p_, plo, phi = poi_ci(A_, B_)
    hyp.append(f"| {hid} | {dict(ALGOS)[algo]} | {lab} | {len(d)} | {fmt(d.mean(), ci, 1)} | {tci} | {md_} | "
               f"{p_:.2f} [{plo:.2f}, {phi:.2f}] | {v} |")
for hid, lab, ca, cb, win in [("H2", "Drift penalty, CrossQ minus SAC", "fixed", "drift", FINAL),
                              ("H5", "Sudden penalty, CrossQ minus SAC", "fixed", "sudden", SUDDEN)]:
    s1, d1 = paired("crossq", ca, cb, win)
    s2, d2 = paired("sac", ca, cb, win)
    common = sorted(set(s1) & set(s2))
    if not common:
        continue
    did = np.array([d1[s1.index(s)] - d2[s2.index(s)] for s in common])
    ci = boot_ci(did)
    md_ = f"{mde(did):.0f}" if len(did) >= 3 else "-"
    tc = t_ci(did)
    tci = "-" if np.isnan(tc[0]) else f"[{tc[0]:.1f}, {tc[1]:.1f}]"
    hyp.append(f"| {hid} | both | {lab} | {len(did)} | {fmt(did.mean(), ci, 1)} | {tci} | {md_} | - | {NOT_TESTABLE} |")
hyp.append("\nH3, H6 and H7 (role of batch normalisation) were not testable: neither variant without batch "
           "normalisation learned the task (LayerNorm pilot; no-BN pilot, Amendment 3).")
hyp.append("\nPositive = the second condition scores lower (a penalty). Verdict rule (pre-registered): "
           "supported if the 95% CI is entirely above 0, contradicted if entirely below 0. MDE = minimum "
           "detectable effect (80% power, paired t-test, alpha 0.05). P(first > second) = probability of improvement "
           "(Agarwal et al., 2021): the chance that a run of the first condition scores higher than a run of the "
           "second, over all pairs of runs of the same seeds, with ties counting a half. 0.5 = no difference.")
open("tables/hypotheses.md", "w").write("\n".join(hyp) + "\n")


# ---------------------------------------------------------------- Table 3: settings and compute
def meta(path):
    out = {}
    for line in open(os.path.join(path, "meta.txt")):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def pkgs(path):
    f = os.path.join(path, "packages.txt")
    out = {}
    if os.path.exists(f):
        for line in open(f):
            if "==" in line:
                k, v = line.strip().split("==", 1)
                out[k.lower()] = v
    return out


groups = {}
for run_dir in sorted(glob.glob(os.path.join(ROOT, "raw", "*_seed*_*"))):
    name = os.path.basename(run_dir)
    group = re.sub(r"_seed\d+_.*", "", name)
    groups.setdefault(group, []).append(run_dir)
comp = ["| Run group | Runs | Exit 0 | Minutes per run (min-max) | GPU-hours | GPU | Key packages |",
        "|---|---|---|---|---|---|---|"]
total = 0.0
for g, dirs in groups.items():
    ms = [meta(d) for d in dirs]
    mins = [float(m.get("wall_minutes", "nan")) for m in ms]
    ok = sum(m.get("exit_code") == "0" for m in ms)
    p = pkgs(dirs[0])
    keys = ", ".join(f"{k} {p[k]}" for k in ("jax", "mujoco", "gymnasium", "myosuite") if k in p)
    gh = np.nansum(mins) / 60
    total += gh
    comp.append(f"| {g} | {len(dirs)} | {ok} | {np.nanmin(mins):.0f}-{np.nanmax(mins):.0f} | {gh:.1f} | "
                f"{ms[0].get('gpu', '').split(',')[0]} | {keys} |")
comp.append(f"\nTotal: {total:.1f} GPU-hours over {sum(len(v) for v in groups.values())} runs "
            "(one run per GPU; Kaggle sessions with 2 GPUs run two at a time). Python "
            f"{meta(next(iter(groups.values()))[0]).get('python', '').replace('Python ', '')}. "
            "Hyperparameters: see `configs/` (TRAIN_ARGS); summary below.")
cq = open("configs/main/handreach_crossq_fixed.cfg").read()
sac = open("configs/main/handreach_sac_fixed.cfg").read()


def args(cfg):
    a = re.search(r'TRAIN_ARGS="([^"]+)"', cfg).group(1).split()
    return {a[i].lstrip("-"): a[i + 1] for i in range(0, len(a) - 1, 2)}


A, B = args(cq), args(sac)
comp += ["", "| Setting | CrossQ | SAC |", "|---|---|---|"]
for k in ["n_neurons", "crossq_style", "bn", "bn_mode", "bn_momentum", "policy_delay", "adam_b1", "lr", "utd",
          "n_critics", "critic_activation"]:
    b = B.get(k)
    if k in ("bn_mode", "bn_momentum") and B.get("bn") == "0":
        b = "n/a (no BN)"
    comp.append(f"| {k} | {A.get(k)} | {b} |")
comp.append("| target network | none (tau = 1, joint forward pass) | tau = 0.005 |")
comp.append("| shared | 500k steps; learning starts 5,000; buffer 1M; batch 256 (sbx/sac/sac.py default); "
            "eval every 5,000 steps, 10 episodes | same |")
open("tables/settings_compute.md", "w").write("\n".join(comp) + "\n")


# ---------------------------------------------------------------- Figure: schedules
fig, ax = plt.subplots(figsize=(3.4, 1.7))
t = np.linspace(0, 500_000, 1001)
sched = {"nofatigue": 0 * t, "fixed": 0.5 + 0 * t, "drift": 0.5 * np.clip(t / 400_000, 0, 1),
         "sudden": np.where(t > 250_000, 0.5, 0.0)}
offset = {"nofatigue": 0, "fixed": 0.006, "drift": 0, "sudden": -0.006}  # keep overlapping lines visible
for c, _, col in CONDS:
    ax.plot(t / 1000, sched[c] + offset[c], color=col, linewidth=1.8, label=LABEL[c],
            linestyle=(0, (4, 2)) if c == "sudden" else "-")
ax.set_xlabel("Environment steps (thousands)")
ax.set_ylabel("Fatigued fraction")
ax.set_yticks([0, 0.25, 0.5])
ax.set_ylim(-0.04, 0.6)
ax.grid(axis="y", color=GRID, linewidth=0.6)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=2, frameon=False)
for ext in ("png", "pdf"):
    fig.savefig(f"figures/schedules.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------- Figure: learning curves
def band(algo, cond, smooth=1):   # no smoothing: means at each evaluation, as measured
    ss = seeds(runs, algo, cond)
    if not ss:
        return None
    L = min(len(runs[(algo, cond, s)]["r"]) for s in ss)
    Y = np.array([np.convolve(runs[(algo, cond, s)]["r"][:L], np.ones(smooth) / smooth, "valid") for s in ss])
    tt = runs[(algo, cond, ss[0])]["t"][:L][smooth // 2: smooth // 2 + Y.shape[1]]
    if len(ss) >= 3:
        B = np.random.default_rng(0).integers(0, len(ss), (2000, len(ss)))
        means = Y[B].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    else:
        lo = hi = None
    return tt, Y.mean(0), lo, hi, len(ss)


def curves_figure(nrows, ncols, figsize, name):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, sharex=True)
    for ax, (a, al) in zip(np.ravel(axes), ALGOS):
        ns = []
        for c, cl, col in CONDS:
            b = band(a, c)
            if b is None:
                continue
            tt, m, lo, hi, n = b
            ns.append(f"{cl}: {n}")
            if lo is not None:
                ax.fill_between(tt / 1000, lo, hi, color=col, alpha=0.2, linewidth=0)
            ax.plot(tt / 1000, m, color=col, linewidth=1.6, label=cl)
        if "0" in random_ref:
            ax.axhline(random_ref["0"], color="#555555", linestyle="--", linewidth=1.0,
                       label=f"Random policy ({random_ref['0']:.0f})".replace("-", "\u2212"))
        ax.axvspan(400, 500, color=GRID, alpha=0.6, linewidth=0, zorder=0)
        marks = ((250, "sudden\ndrop"), (400, "drift\nends")) if a == "crossq" else ((400, "drift\nends"),)
        for xv, lab in marks:
            ax.axvline(xv, color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8, zorder=1)
            ax.text(xv, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=6.2, color=MUTED, linespacing=0.95)
        title = "CrossQ, n = 8 seeds per condition (Sudden n = 5)" if a == "crossq" else "SAC, n = 5 seeds per condition (Sudden not run)"
        ax.set_title(title, fontsize=8, pad=16)
        ax.set_ylabel("Evaluation return")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.ravel(axes)[-1].set_xlabel("Environment steps (thousands)")
    if ncols > 1:
        np.ravel(axes)[0].set_xlabel("Environment steps (thousands)")
        np.ravel(axes)[1].set_ylabel("")
    h, l = np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.09 if ncols > 1 else 1.1),
               ncol=5 if ncols > 1 else 2, frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.08, hspace=0.42)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"figures/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


curves_figure(1, 2, (7.0, 2.4), "main_curves")            # two-column width
curves_figure(2, 1, (3.4, 4.2), "main_curves_column")     # one-column width, for the paper


# ---------------------------------------------------------------- Figure: paired comparisons (Cumming estimation plot)
# Top row: each seed's return under both conditions, joined by a line (the pairing).
# Bottom row: the paired mean difference with its bootstrap sampling distribution, 95% bootstrap CI,
# 95% t-interval and the +/- minimum detectable effect. CrossQ only (SAC did not learn the task).
CCOL = {c: col for c, _, col in CONDS}
CNAME = {"nofatigue": "No fatigue", "fixed": "Fixed", "drift": "Drift", "sudden": "Sudden"}
PANELS = [("Cost of fatigue", "nofatigue", "fixed", FINAL), ("Drift penalty (H1)", "fixed", "drift", FINAL),
          ("Sudden penalty (H4)", "fixed", "sudden", SUDDEN)]
fig = plt.figure(figsize=(3.4, 3.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=1.05, wspace=0.12, left=0.15, right=0.99, top=0.92, bottom=0.17)
top = [fig.add_subplot(gs[0, k]) for k in range(3)]
bot = [fig.add_subplot(gs[1, k]) for k in range(3)]
for k, (title, ca, cb, win) in enumerate(PANELS):
    ss = sorted(set(seeds(runs, "crossq", ca)) & set(seeds(runs, "crossq", cb)))
    A = np.array([window(runs[("crossq", ca, s_)], win) for s_ in ss])
    Bv = np.array([window(runs[("crossq", cb, s_)], win) for s_ in ss])
    d = A - Bv
    ax = top[k]
    for ya, yb in zip(A, Bv):
        ax.plot([0, 1], [ya, yb], color="#b9b8b3", lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(A)), A, s=10, color=CCOL[ca], zorder=2, linewidths=0)
    ax.scatter(np.ones(len(Bv)), Bv, s=10, color=CCOL[cb], zorder=2, linewidths=0)
    for x, v, c in ((0, A, ca), (1, Bv, cb)):
        ax.plot([x - 0.22, x + 0.22], [v.mean(), v.mean()], color=CCOL[c], lw=1.8, zorder=3, solid_capstyle="butt")
        ax.plot([x - 0.13, x + 0.13], [np.median(v), np.median(v)], color=INK, lw=0.9, ls=(0, (1.2, 1)), zorder=4)  # median
    ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([CNAME[ca], CNAME[cb]], fontsize=6.6)
    ax.set_title(f"{title}\nn = {len(ss)}", fontsize=6.8, pad=3, linespacing=1.1)
    ax.set_ylim(250, 680)
    ax.grid(axis="y", color=GRID, lw=0.5)
    # difference panel
    ax = bot[k]
    bs = np.random.default_rng(0).choice(d, (10_000, len(d))).mean(1)
    kde = stats.gaussian_kde(bs, bw_method=0.35)
    yy = np.linspace(bs.min(), bs.max(), 200)
    w = kde(yy); w = 0.42 * w / w.max()
    ax.fill_betweenx(yy, 0, w, color="#c4c3bd", lw=0, zorder=1)
    m_ = mde(d)
    ax.axhspan(-m_, m_, xmin=0.08, xmax=0.92, color="#f3f2ee", lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ci_, tc = boot_ci(d), t_ci(d)
    ax.plot([0, 0], tc, color=INK, lw=0.6, zorder=2)
    for e in tc:
        ax.plot([-0.05, 0.05], [e, e], color=INK, lw=0.6, zorder=2)
    ax.plot([0, 0], ci_, color=INK, lw=2.2, zorder=3, solid_capstyle="butt")
    ax.scatter([0], [d.mean()], s=22, color=INK, zorder=4, edgecolors="white", linewidths=0.6)
    M = lambda v: f"{v:.0f}".replace("-", "\u2212")  # noqa: E731
    ax.text(0.5, 1.03, f"{M(d.mean())} [{M(ci_[0])}, {M(ci_[1])}]", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.4, color=INK)
    ax.set_xlim(-0.5, 0.6)
    ax.set_xticks([])
    ax.set_ylim(-200, 260)
    ax.grid(axis="y", color=GRID, lw=0.5)
for row in (top, bot):
    for j, ax in enumerate(row):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", labelsize=6.4, length=2, width=0.5)
        ax.tick_params(axis="x", length=0)
        if j:
            ax.tick_params(axis="y", labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
for ax in bot:
    ax.spines["bottom"].set_visible(False)
top[0].set_ylabel("Evaluation return", fontsize=7)
bot[0].set_ylabel("Paired difference\n(positive = cost)", fontsize=7, linespacing=1.1)
fig.text(0.01, 0.985, "a", fontsize=9, weight="bold", va="top")
fig.text(0.01, 0.47, "b", fontsize=9, weight="bold", va="top")
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
dot = lambda c, lab: Line2D([], [], ls="none", marker="o", ms=3.6, mfc=c, mec="none", label=lab)  # noqa: E731
leg_a = [dot(CCOL[c], CNAME[c]) for c in ("nofatigue", "fixed", "drift", "sudden")] + [
    Line2D([], [], color=MUTED, lw=1.8, label="Mean (bar)"),
    Line2D([], [], color=INK, lw=0.9, ls=(0, (1.2, 1)), label="Median"),
    Line2D([], [], color="#b9b8b3", lw=0.8, label="Same seed")]
top[1].legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=6,
              handlelength=1.4, columnspacing=0.9, handletextpad=0.4, borderaxespad=0)
leg_b = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc=INK, mec="white", mew=0.6, label="Mean difference"),
         Line2D([], [], color=INK, lw=2.2, label="95% bootstrap CI"),
         Line2D([], [], color=INK, lw=0.6, marker="_", ms=5, label="95% t-interval"),
         Patch(fc="#c4c3bd", ec="none", label="Bootstrap distribution"),
         Patch(fc="#f3f2ee", ec="#c4c3bd", lw=0.4, label="\u00b1 MDE (80% power)")]
bot[1].legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False, fontsize=6,
              handlelength=1.4, columnspacing=0.9, handletextpad=0.4, borderaxespad=0)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"figures/main_differences.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure: penalty over training (paired, per evaluation)
def paired_curve(a_cond, b_cond, smooth=1):   # no smoothing
    ss = sorted(set(seeds(runs, "crossq", a_cond)) & set(seeds(runs, "crossq", b_cond)))
    L = min(min(len(runs[("crossq", c, s)]["r"]) for s in ss) for c in (a_cond, b_cond))
    D = np.array([np.convolve(runs[("crossq", a_cond, s)]["r"][:L] - runs[("crossq", b_cond, s)]["r"][:L],
                              np.ones(smooth) / smooth, "valid") for s in ss])
    tt = runs[("crossq", a_cond, ss[0])]["t"][:L][smooth // 2: smooth // 2 + D.shape[1]]
    B = np.random.default_rng(0).integers(0, len(ss), (2000, len(ss)))
    lo, hi = np.percentile(D[B].mean(1), [2.5, 97.5], axis=0)
    return tt / 1000, D.mean(0), lo, hi, len(ss)


fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.7), sharex=True, sharey=True)
curves = {c: paired_curve("fixed", c) for c in ("drift", "sudden")}
ylim = 50 * np.ceil(max(max(abs(c[2]).max(), abs(c[3]).max()) for c in curves.values()) / 50)
for ax, cond, win, wlab, mark in ((axes[0], "drift", (400, 500), "H1 window", (400, "drift ends")),
                                  (axes[1], "sudden", (255, 350), "H4 window", (250, "sudden drop"))):
    tt, m, lo, hi, n = curves[cond]
    ax.axvspan(*win, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ax.fill_between(tt, lo, hi, color=COLOR[cond], alpha=0.2, linewidth=0)
    ax.plot(tt, m, color=COLOR[cond], linewidth=1.5)
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.axvline(mark[0], color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
    # labels sit in a strip above the plotting area, so they never cover the data:
    # the event label ends just left of its line, the window label starts inside its band
    strip = dict(xycoords=("data", "axes fraction"), textcoords="offset points", va="bottom",
                 fontsize=6.5, color=MUTED, annotation_clip=False)
    ax.annotate(mark[1], (mark[0], 1.0), xytext=(-2, 2), ha="right", **strip)
    ax.annotate(wlab, (win[0], 1.0), xytext=(2, 2), ha="left", **strip)
    ax.plot([mark[0], mark[0]], [1.0, 1.06], transform=ax.get_xaxis_transform(), color=MUTED,
            linewidth=0.8, linestyle=(0, (2, 2)), clip_on=False)
    ax.set_title(f"Fixed minus {LABEL[cond]} (n = {n} seed pairs)", fontsize=8, pad=14)
    ax.set_ylabel("Penalty in return")
    ax.set_ylim(-ylim, ylim)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[1].set_xlabel("Environment steps (thousands)")
fig.subplots_adjust(hspace=0.55)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"figures/penalty_time.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------- Figure: around the sudden drop (seeds with a Sudden run)
SS = seeds(runs, "crossq", "sudden")
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for c in ("nofatigue", "fixed", "sudden"):
    t = runs[("crossq", c, SS[0])]["t"]
    m = (t > 195_000) & (t <= 350_000)
    Y = np.array([runs[("crossq", c, s)]["r"][m] for s in SS])
    B = np.random.default_rng(0).integers(0, len(SS), (2000, len(SS)))
    lo, hi = np.percentile(Y[B].mean(1), [2.5, 97.5], axis=0)
    ax.fill_between(t[m] / 1000, lo, hi, color=COLOR[c], alpha=0.2, linewidth=0)
    ax.plot(t[m] / 1000, Y.mean(0), color=COLOR[c], linewidth=1.4, marker="o", markersize=2.2,
            label=f"{LABEL[c]} (n = {len(SS)})")
if "0" in random_ref:   # baseline, and an axis that reaches it, so gaps are judged against the full range
    ax.axhline(random_ref["0"], color="#555555", linestyle="--", linewidth=1.0,
               label=f"Random policy ({random_ref['0']:.0f})".replace("-", "\u2212"))
ax.set_ylim(-100, 700)
ax.axvline(250, color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
ax.text(252, 690, "sudden drop", ha="left", va="top", fontsize=6.5, color=MUTED)
ax.set_xlabel("Environment steps (thousands)")
ax.set_ylabel("Evaluation return")
ax.set_xlim(195, 350)
ax.grid(axis="y", color=GRID, linewidth=0.6)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=False, fontsize=7, handlelength=1.6)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"figures/sudden_zoom.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

print(open("tables/main_results.md").read())
print(open("tables/hypotheses.md").read())
print("saved figures/schedules.*, main_curves.*, main_differences.*, tables/main_results.*, "
      "tables/hypotheses.md, tables/settings_compute.md")


# ---------------------------------------------------------------- Sudden: before / after the jump (Amendment 2, secondary)
SW = [(200_000, 250_000, "200-250k (before)"), (250_000, 255_000, "255k (first after)"),
      (255_000, 300_000, "255-300k"), (300_000, 350_000, "300-350k"), FINAL + ("400-500k",)]
sd = ["| Condition | Seeds | " + " | ".join(l for _, _, l in SW) + " |", "|---" * (len(SW) + 2) + "|"]
SUDDEN_SEEDS = set(seeds(runs, "crossq", "sudden"))
for c in ("sudden", "fixed", "nofatigue"):
    ss = sorted(set(seeds(runs, "crossq", c)) & SUDDEN_SEEDS)   # same seeds in every row
    if not ss:
        continue
    vals = [np.mean([window(runs[("crossq", c, s)], (a, b)) for s in ss]) for a, b, _ in SW]
    sd.append(f"| {LABEL[c]} | {len(ss)} | " + " | ".join(f"{v:.0f}" for v in vals) + " |")
sd.append("\nCrossQ mean evaluation return per window (mean over the seeds that have a Sudden run). Sudden and No fatigue are identical "
          "conditions until 250k, so their difference before the jump shows run-to-run variation alone "
          "(GPU computation is not bit-for-bit deterministic, so same-seed runs diverge once training starts).")
if seeds(runs, "crossq", "sudden"):
    open("tables/sudden_crossq.md", "w").write("\n".join(sd) + "\n")
    print("\n".join(sd))
