"""Export compact presentation charts from the current Chapter 4 summaries."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "presentation"
ORDER = ["LR_OFF", "LR_ON", "LSVC_OFF", "LSVC_ON", "XGB_OFF", "XGB_ON", "RF", "MLP"]
LABELS = [s.replace("_", " ").replace("XGB", "XGBoost").replace("OFF", "off").replace("ON", "on") for s in ORDER]
summary = pd.read_csv(ROOT / "figures" / "ch4_model_summary.csv")
chapter = (ROOT / "source" / "chapter4.tex").read_text()
data = summary.query("Evaluation == 'Test' and Experiment == 'Dataset'").set_index("Configuration").loc[ORDER]
seed = summary.query("Evaluation == 'Test' and Experiment == 'Stochastic'").set_index("Configuration").loc[ORDER]

# Check plotted means against the manuscript's tables at their reported precision.
for label, checks in [
    ("tab:ch4-instability-stochastic", [(seed, "Mean_Defendant_SD", 0), (seed, "Mean_Top_K_Jaccard", 4)]),
    ("tab:ch4-fairness", [(data, "Mean_FPR_Gap", 0), (seed, "Mean_FPR_Gap", 1)]),
]:
    table = next(t for t in re.findall(r"\\begin\{table\}.*?\\end\{table\}", chapter, re.S) if label in t)
    for config in ORDER:
        row = next(line for line in table.splitlines() if line.startswith(config.replace("_", r"\_") + " &"))
        cells = row.split(" & ")[1:]
        for frame, column, index in checks:
            raw = cells[index].replace("\\\\", "").strip()
            value = float(raw) if "$" not in raw else 1.29e-6
            assert abs(frame.loc[config, column] - value) <= 0.000050001, (config, column)

OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


y = np.arange(len(ORDER))
fig, ax = plt.subplots(figsize=(11.5, 5.8))
fig.subplots_adjust(left=0.20, right=0.79, top=0.83, bottom=0.19)
colors = ["#547C98"] * 6 + ["#D78B39", "#B94747"]
ax.barh(y, seed.Mean_Defendant_SD, color=colors, height=0.62)
ax.set(yticks=y, yticklabels=LABELS, xlim=(0, 0.076))
ax.invert_yaxis()
ax.set_xlabel("Mean prediction SD (lower = more stable)", labelpad=10)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#E6E9EC")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=10)
for i, (sd, jaccard) in enumerate(zip(seed.Mean_Defendant_SD, seed.Mean_Top_K_Jaccard)):
    label = "0" if sd < 1e-12 else ("1.29 × 10⁻⁶" if ORDER[i] == "LR_ON" else f"{sd:.4f}")
    ax.text(sd + 0.001, i, label, va="center", fontsize=12)
    ax.text(1.12, i, f"{jaccard:.4f}", transform=ax.get_yaxis_transform(), va="center", ha="center", fontsize=12)
ax.text(1.12, 1.04, "Top-10%\nJaccard ↑", transform=ax.transAxes, ha="center", fontsize=12)
fig.suptitle("Instability from random-seed changes", fontsize=21, y=0.97)
fig.text(0.5, 0.045, "Fixed test set · Means across ten training folds · Higher Jaccard = more stable high-risk membership", ha="center", fontsize=10)
save(fig, "slide2_stochastic_instability")

fig, ax = plt.subplots(figsize=(11.5, 5.8))
fig.subplots_adjust(left=0.20, right=0.97, top=0.80, bottom=0.20)
for offset, frame, color, label in [(-0.18, data, "#547C98", "Dataset changes"), (0.18, seed, "#D78B39", "Seed changes")]:
    ax.barh(y + offset, frame.Mean_FPR_Gap, height=0.32, color=color, label=label)
    for i, value in enumerate(frame.Mean_FPR_Gap):
        ax.text(value + 0.006, i + offset, f"{value:.4f}", va="center", fontsize=10)
ax.set(yticks=y, yticklabels=LABELS, xlim=(0, 0.71))
ax.invert_yaxis()
ax.set_xlabel("Mean maximum racial-group FPR gap (lower = smaller gap)", labelpad=10)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#E6E9EC")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=10)
fig.suptitle("Racial-group false-positive-rate gaps", fontsize=21, y=0.97)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=12)
fig.text(0.5, 0.045, "Fixed test set · Means of per-run maximum-minus-minimum gaps across ten folds\nSmall groups affect this measure: Asian and Native American non-recidivist counts were 3 and 2.", ha="center", fontsize=10)
save(fig, "slide4_fairness_fpr_gaps")

print(f"Exported PNG and SVG charts to {OUT}")
