"""Value estimates against true returns (HYPOTHESIS.md, Amendment 6). Run after Batch 11 is in results/raw.

    python scripts/analyze_values.py results

Reads value_estimates.npz from every value_handreach_crossq_{fixed,sudden,drift}_seed* run and writes
  tables/value_estimates.md   V1-V3 with the mean, per-seed values and 95% t-interval
  figures/value_estimates.*   critic's estimate (solid) and true soft return (dashed) per condition,
                              mean over seeds with 95% bootstrap bands, against environment steps

Each check averages the 10 episodes of that check first, so every seed contributes one value per check.
"""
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
INK, MUTED, GRID = "#2b2a28", "#6b6a66", "#e4e3df"
COND = [("fixed", "Fixed 0.5", "#2a78d6"), ("drift", "Drift 0 to 0.5", "#eb6834"), ("sudden", "Sudden at 250k", "#c4489c")]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

runs = {}
for f in sorted(glob.glob(os.path.join(ROOT, "raw", "value_handreach_crossq_*_seed*_*", "value_estimates.npz"))):
    m = re.search(r"value_handreach_crossq_(\w+?)_seed(\d+)_", f)
    d = np.load(f)
    runs[(m.group(1), int(m.group(2)))] = dict(t=d["timesteps"], q=d["q_estimate"].mean(1),
                                               g=d["soft_return"].mean(1), lvl=d["fatigue_level"])
if not runs:
    sys.exit("No value_estimates.npz found under results/raw/value_handreach_crossq_*.")
SEEDS = sorted({s for (_, s) in runs if all((c, s) in runs for c, _, _ in COND)})
print("seeds with all three conditions:", SEEDS)


def win(run, key, lo, hi):
    m = (run["t"] > lo) & (run["t"] <= hi)
    return run[key][m].mean()


def err(c, s, lo, hi):
    r = runs[(c, s)]
    return win(r, "q", lo, hi) - win(r, "g", lo, hi)


def t_ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


rows = [
    ("V1 (primary): change in error after the drop, Sudden minus Fixed",
     [(err("sudden", s, 255e3, 300e3) - err("sudden", s, 205e3, 250e3))
      - (err("fixed", s, 255e3, 300e3) - err("fixed", s, 205e3, 250e3)) for s in SEEDS]),
    ("V2: error during the ramp (100k-400k), Drift minus Fixed",
     [err("drift", s, 100e3, 400e3) - err("fixed", s, 100e3, 400e3) for s in SEEDS]),
] + [(f"V3: final error (410k-500k), {lab}", [err(c, s, 405e3, 500e3) for s in SEEDS]) for c, lab, _ in COND]
md = ["# Value estimates against true returns (Amendment 6, exploratory)", "",
      f"Seeds {', '.join(map(str, SEEDS))}. Error = critic's estimate Q(s0, a0) minus true soft discounted return "
      "from s0, mean over the 10 episodes of each check, then over the checks in the window.", "",
      "| Quantity | Mean | 95% t-interval | Per seed | Same sign in all seeds |", "|---|---|---|---|---|"]
for name, v in rows:
    v = np.asarray(v)
    lo, hi = t_ci(v) if len(v) >= 2 else (np.nan, np.nan)
    same = "yes" if (np.all(v > 0) or np.all(v < 0)) else "no"
    md.append(f"| {name} | {v.mean():.1f} | [{lo:.1f}, {hi:.1f}] | {', '.join(f'{x:.1f}' for x in v)} | {same} |")
open("tables/value_estimates.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))

# ---------------------------------------------------------------- figure, one column of the paper
fig, axes = plt.subplots(3, 1, figsize=(3.4, 4.6), sharex=True, sharey=True)
for ax, (c, lab, col) in zip(axes, COND):
    t = runs[(c, SEEDS[0])]["t"] / 1e3
    for key, ls, name in (("q", "-", "critic's estimate"), ("g", "--", "true soft return")):
        Y = np.array([runs[(c, s)][key][:len(t)] for s in SEEDS])
        B = np.random.default_rng(0).integers(0, len(SEEDS), (2000, len(SEEDS)))
        lo, hi = np.percentile(Y[B].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(t, lo, hi, color=col, alpha=0.25 if key == "q" else 0.12, lw=0)
        ax.plot(t, Y.mean(0), ls, color=col, lw=1.3, label=f"{name}")
    if c == "sudden":
        ax.axvline(250, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.annotate("sudden drop", (250, 1.0), xycoords=("data", "axes fraction"), xytext=(-2, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6.2, color=MUTED)
    if c == "drift":
        ax.axvspan(0, 400, color=GRID, alpha=0.5, lw=0, zorder=0)
        ax.annotate("ramp", (400, 1.0), xycoords=("data", "axes fraction"), xytext=(-2, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6.2, color=MUTED)
    ax.set_title(f"{lab} (n = {len(SEEDS)})", fontsize=7.5, loc="left", pad=10)
    ax.set_ylabel("Discounted return\nfrom the first state", fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.2, loc="lower right")
axes[-1].set_xlabel("Environment steps (thousands)")
axes[-1].set_xlim(0, 500)
fig.tight_layout(h_pad=0.6)
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"figures/value_estimates.{ext}", dpi=300, bbox_inches="tight")
print("wrote tables/value_estimates.md, figures/value_estimates.{pdf,png,svg}")
