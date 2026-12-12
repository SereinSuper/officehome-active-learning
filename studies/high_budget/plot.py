"""Plot paired propagation gains across the original and extended label budgets."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--results", type=Path, required=True)
args = parser.parse_args()

source = args.repo / "studies/13_so400m_active/results/metrics.json"
archive = json.loads(source.read_text(encoding="utf-8"))
indexed = {
    (r["budget"], r["arm"], r["split"], r["domain"], r["seed"]): r["accuracy"] for r in archive
    if r["arm"] in {"fixed", "propagation"}
}
paired = {}
for budget in (130, 260, 390, 520):
    paired[budget] = [
        100 * (value - indexed[budget, "fixed", split, domain, seed])
        for (b, arm, split, domain, seed), value in indexed.items() if b == budget and arm == "propagation"
    ]
with (args.results / "paired_results.csv").open(encoding="utf-8-sig", newline="") as stream:
    new_rows = list(csv.DictReader(stream))
for budget in (780, 1040):
    paired[budget] = [100 * float(r["delta"]) for r in new_rows if int(r["budget"]) == budget]
assert all(len(v) == 18 for v in paired.values())

plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
f, ax = plt.subplots(figsize=(9.2, 4.65), dpi=170)
ax.axhline(0, color="#768798", lw=1, ls="--", zorder=1)
axis = list(paired)
avg = [mean(paired[b]) for b in axis]
for i, (b, group) in enumerate(paired.items()):
    color = "#165a8a" if b <= 520 else "#08786d"
    offsets = [((j % 6) - 2.5) * 3.9 for j in range(len(group))]
    ax.scatter([b + off for off in offsets], group, alpha=.32, color=color, s=22, zorder=3)
    ax.scatter(b, avg[i], s=55, color=color, zorder=5, edgecolors="white", linewidths=.7)
    label = f"{avg[i]:+.2f}"
    ax.annotate(label, (b, avg[i]), xytext=(0, 13 if avg[i] >= .08 else -20),
                textcoords="offset points", ha="center", color=color, weight="bold",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": .88})
ax.plot(axis[:4], avg[:4], lw=2, color="#165a8a", label="原有预算", zorder=4)
ax.plot(axis[3:], avg[3:], lw=2, color="#08786d", label="新增预算", zorder=4)
ax.set(xticks=axis, xlim=(85, 1085), xlabel="每个目标域的真实标注数（张）",
       ylabel="加入传播后的准确率变化（百分点）")
ax.yaxis.set_major_locator(MultipleLocator(.5))
ax.set_title("近邻传播在不同标注预算下的收益", loc="left", color="#142c44", weight="bold", pad=14)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper right", frameon=False)
ax.grid(axis="y", linestyle=":", alpha=.25)
ax.set_axisbelow(True)
f.text(.12, .018, "每个预算的浅色点为 18 个配对条件，实线标记为三域平均变化。", color="#496277", fontsize=9)
f.tight_layout(rect=(0, .06, 1, 1))
f.savefig(args.results / "propagation_budget_gain.png", facecolor="white")
plt.close(f)
