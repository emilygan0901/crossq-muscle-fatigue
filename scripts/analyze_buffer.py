"""Buffer-dilution test (HYPOTHESIS.md, Amendment 5). Run after Batch 10 is in results/raw.

    python scripts/analyze_buffer.py results

Compares CrossQ Fixed and Sudden trained with a 50k replay buffer (buffer_handreach_crossq_*_buf50k)
with the main 1M-buffer runs of the same seeds (main_handreach_crossq_{fixed,sudden}), paired by seed.

Writes
  tables/buffer_test.md      B1-B5 with mean, 95% bootstrap CI, 95% t-interval, MDE, and the verdict
  figures/buffer_curves.*    CrossQ Fixed and Sudden learning curves, 1M and 50k buffer, mean and 95% band

Definitions are the ones fixed in Amendment 5: W = evaluations at 255k-350k, final = 400k-500k,
first = the evaluation at 255k. Intervals use the same functions and RNG seed as analyze_main.py.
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
W, FINAL, FIRST = (250_000, 350_000), (400_000, 500_000), 255_000
INK, MUTED, GRID = "#2b2a28", "#6b6a66", "#e4e3df"
COLOR = {"fixed": "#2a78d6", "sudden": "#eda100"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)


def load():
    """runs[(buffer, cond, seed)] with buffer in {'1M', '50k'}; the newest run wins if a seed was rerun."""
    pats = {"1M": r"main_handreach_crossq_(fixed|sudden)_seed(\d+)_",
            "50k": r"buffer_handreach_crossq_(fixed|sudden)_buf50k_seed(\d+)_"}
    runs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "raw", "*", "evaluations.npz"))):
        name = os.path.basename(os.path.dirname(f))
        for buf, p in pats.items():
            m = re.match(p, name)
            if m:
                d = np.load(f)
                runs[(buf, m.group(1), int(m.group(2)))] = dict(
                    t=d["timesteps"], r=d["results"].mean(1), s=d["successes"].mean(1))
    return runs


def window(run, w, key="r"):
    m = (run["t"] > w[0]) & (run["t"] <= w[1])
    return run[key][m].mean()


def at(run, step, key="r"):
    return run[key][np.argmin(np.abs(run["t"] - step))]


def boot_ci(x, n=10_000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def mde(d):
    n = len(d)
    if n < 3:
        return np.nan
    return (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * np.std(d, ddof=1) / np.sqrt(n)


runs = load()
SEEDS = sorted(s for s in range(0, 1000)
               if all((b, c, s) in runs for b in ("1M", "50k") for c in ("fixed", "sudden")))
missing = sorted({s for (_, _, s) in runs} - set(SEEDS))
print(f"complete seed sets: {SEEDS}" + (f"  (incomplete, left out: {missing})" if missing else ""))
if len(SEEDS) < 3:
    sys.exit("Need at least 3 seeds with all four runs (1M/50k x Fixed/Sudden).")


def per_seed(f):
    return np.array([f(s) for s in SEEDS])


R = lambda b, c, s: runs[(b, c, s)]  # noqa: E731
pen = lambda b, w: per_seed(lambda s: window(R(b, "fixed", s), w) - window(R(b, "sudden", s), w))  # noqa: E731
pen_first = lambda b: per_seed(lambda s: at(R(b, "fixed", s), FIRST) - at(R(b, "sudden", s), FIRST))  # noqa: E731

rows = [
    ("B1 (primary): penalty 50k minus penalty 1M, 255k-350k", pen("50k", W) - pen("1M", W)),
    ("B2: penalty with 50k buffer (Fixed - Sudden), 255k-350k", pen("50k", W)),
    ("  for reference: penalty with 1M buffer, 255k-350k", pen("1M", W)),
    ("B3: penalty 50k minus penalty 1M, first evaluation (255k)", pen_first("50k") - pen_first("1M")),
    ("B3: penalty with 50k buffer, first evaluation (255k)", pen_first("50k")),
    ("B4: penalty with 50k buffer, final 400k-500k", pen("50k", FINAL)),
    ("B4: Fixed 50k minus Fixed 1M, final 400k-500k",
     per_seed(lambda s: window(R("50k", "fixed", s), FINAL) - window(R("1M", "fixed", s), FINAL))),
    ("B5: Fixed 50k minus Fixed 1M, 255k-350k",
     per_seed(lambda s: window(R("50k", "fixed", s), W) - window(R("1M", "fixed", s), W))),
]

solved = per_seed(lambda s: window(R("50k", "fixed", s), FINAL, "s"))
valid = solved.mean() >= 0.20
b1 = rows[0][1]
lo = boot_ci(b1)[0]
if not valid:
    verdict = (f"NON-INFORMATIVE: Fixed with the 50k buffer solved {solved.mean():.0%} of final-window "
               "episodes (< 20%), so the small buffer broke learning itself.")
elif lo > 0:
    verdict = "SUPPORTS buffer dilution: the lower end of the 95% bootstrap CI of B1 is above 0."
else:
    verdict = (f"NO EVIDENCE for buffer dilution at this sensitivity (B1 CI includes 0, MDE "
               f"{mde(b1):.0f}). Not evidence against it.")

lines = ["# Buffer-dilution test (Amendment 5)", "",
         f"Seeds: {', '.join(map(str, SEEDS))} (paired). Return differences in reward points. "
         "Positive B1 = larger penalty for the sudden change with the small buffer.", "",
         "| Quantity | Mean | 95% bootstrap CI | 95% t-interval | MDE | Per seed |",
         "|---|---|---|---|---|---|"]
for name, d in rows:
    b, t = boot_ci(d), t_ci(d)
    lines.append(f"| {name} | {d.mean():.1f} | [{b[0]:.1f}, {b[1]:.1f}] | [{t[0]:.1f}, {t[1]:.1f}] | "
                 f"{mde(d):.0f} | {', '.join(f'{v:.0f}' for v in d)} |")
lines += ["", f"Validity check: Fixed 50k solved fraction, final window, mean {solved.mean():.0%} "
          f"(per seed {', '.join(f'{v:.0%}' for v in solved)}). Threshold 20%.", "",
          f"**Verdict (Amendment 5 rule): {verdict}**", ""]
# ---- post hoc (written after seeing Batch 10, not part of Amendment 5): gap added by the drop, as in
# scripts/analyze_sudden_windows.py. Removes the pre-drop gap, which Amendment 5 did not anticipate.
PRE = (200_000, 250_000)
gap = lambda b, s, w: window(R(b, "fixed", s), w) - window(R(b, "sudden", s), w)  # noqa: E731
added = {b: per_seed(lambda s: gap(b, s, W) - gap(b, s, PRE)) for b in ("1M", "50k")}
lines += ["## Post hoc (not pre-registered)", "",
          "Gap added by the drop = (Fixed - Sudden over 255k-350k) minus (Fixed - Sudden over 200k-250k).", "",
          "| Quantity | Mean | 95% bootstrap CI | 95% t-interval | MDE | Per seed |", "|---|---|---|---|---|---|"]
for name, d in [("Pre-drop gap, 50k (Fixed - Sudden, 200k-250k)", per_seed(lambda s: gap("50k", s, PRE))),
                ("Pre-drop gap, 1M", per_seed(lambda s: gap("1M", s, PRE))),
                ("Gap added by the drop, 1M", added["1M"]),
                ("Gap added by the drop, 50k", added["50k"]),
                ("Gap added, 50k minus 1M", added["50k"] - added["1M"])]:
    b, t = boot_ci(d), t_ci(d)
    lines.append(f"| {name} | {d.mean():.1f} | [{b[0]:.1f}, {b[1]:.1f}] | [{t[0]:.1f}, {t[1]:.1f}] | "
                 f"{mde(d):.0f} | {', '.join(f'{v:.0f}' for v in d)} |")
lines.append("")
open("tables/buffer_test.md", "w").write("\n".join(lines))
print("\n".join(lines))

# ---------------------------------------------------------------- figure (one column of the paper)
LAB = {"fixed": "Fixed 0.5", "sudden": "Sudden at 250k"}
_rf = os.path.join(ROOT, "random", "myoFatiHandReachRandomDrift-v0_fatigue0.npz")
RANDOM = float(np.load(_rf)["returns"].mean()) if os.path.exists(_rf) else None
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85), sharey=True)
for ax, buf, title in zip(axes, ("1M", "50k"), ("1M buffer (main runs)", "50k buffer")):
    for c in ("fixed", "sudden"):
        t = R(buf, c, SEEDS[0])["t"]
        y = np.array([R(buf, c, s)["r"] for s in SEEDS])
        b = np.random.default_rng(0).choice(len(SEEDS), (2000, len(SEEDS)))
        lo_, hi_ = np.percentile(y[b].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(t / 1e3, lo_, hi_, color=COLOR[c], alpha=0.18, lw=0)
        ax.plot(t / 1e3, y.mean(0), color=COLOR[c], lw=1.2, label=f"{LAB[c]} (n = {len(SEEDS)})")
    ax.axvspan(250, 350, color=GRID, alpha=0.6, lw=0, zorder=0)
    if RANDOM is not None:
        ax.axhline(RANDOM, color=MUTED, ls=(0, (3, 3)), lw=0.9)
        ax.text(495, RANDOM + 12, "random policy", color=MUTED, fontsize=5.8, ha="right")
    ax.axvline(250, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.annotate("drop", (250, 1.0), xycoords=("data", "axes fraction"), xytext=(-2, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.plot([250, 250], [1.0, 1.06], transform=ax.get_xaxis_transform(), color=MUTED, lw=0.8,
            ls=(0, (2, 2)), clip_on=False)
    ax.set_title(title, fontsize=7.5, pad=12)
    ax.set_xlabel("Environment steps (thousands)", fontsize=7)
    ax.set_xticks([0, 250, 500])
    ax.set_ylim(-80, 650)
    ax.tick_params(labelsize=6.4, length=2, width=0.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Evaluation return", fontsize=7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"figures/buffer_curves.{ext}", dpi=300, bbox_inches="tight")
print("wrote tables/buffer_test.md, figures/buffer_curves.{pdf,png,svg}")
