"""Audit the saturation experiment and summarize how accuracy changes with more real labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from report import manifest_path

SPLITS = ("original", "20261217")
DOMAINS = {"Real": "实拍图", "Clipart": "剪贴画", "Art": "艺术图"}
PAST_BUDGETS = (520, 780, 1040)
NEXT_BUDGETS = (1300, 1560)
SOURCE_TRAIN = 3849


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(predictions, truth):
    assert predictions.shape == truth.shape and np.isin(predictions, np.arange(65)).all()
    matches = predictions == truth
    return {
        "accuracy": float(matches.mean()),
        "macro_recall": float(np.mean([matches[truth == cls].mean() for cls in range(65)])),
    }


def validate_case(folder, test_truth, expected):
    marker = read(folder / "case.json")
    path = folder / "predictions.npz"
    assert sha(path) == marker["prediction_sha256"]
    assert marker["test_images"] == len(test_truth)
    with np.load(path) as data:
        assert set(data.files) == set(expected(marker))
        for name, scores in expected(marker).items():
            for metric, value in metrics(data[name], test_truth).items():
                assert abs(value - scores[metric]) < 1e-12
    return marker


def audit(repo, previous, out):
    split_data = read(repo / "studies/09_backbone_active_learning/results/protocol.json")
    manifest = manifest_path(repo)
    assert sha(manifest) == split_data["manifest_sha256"]
    truth = np.array([item["label"] for item in read(manifest)["records"]], dtype=np.int64)
    past, results = [], []
    with (previous / "paired_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            past.append(dict(split=r["split"], domain=r["domain"], seed=int(r["seed"]),
                             budget=int(r["budget"]), arm="fixed", accuracy=float(r["fixed_accuracy"]),
                             macro_recall=float(r["fixed_macro_recall"])))
    assert len(past) == 54
    elapsed = {}
    for split in SPLITS:
        protocol = read(out / split / "protocol.json")
        assert protocol["split"] == split and protocol["prior_protocol_sha256"] == sha(previous / "protocol.json")
        assert protocol["source_train"] == SOURCE_TRAIN and protocol["full_target_uses_every_pool_image"]
        timing = read(out / split / "timing.json")
        assert timing["cases"] == 9
        elapsed[split] = timing["seconds"]
        for domain in DOMAINS:
            indices = split_data["splits"][split][domain]
            pool, test = np.array(indices["train"]), np.array(indices["test"])
            assert not np.intersect1d(pool, test).size
            for seed in split_data["seeds"]:
                folder = out / split / domain / str(seed)
                case = validate_case(folder, truth[test], lambda marker: marker["rows"])
                selected = np.asarray(case["queried_ids"])
                prior = read(previous / "cases" / split / domain / str(seed) / "case.json")
                np.testing.assert_array_equal(selected[:1040], prior["queried_ids"])
                assert len(selected) == len(set(selected)) == 1560
                assert np.isin(selected, pool).all() and case["replay_1040_exact"]
                for key, scores in case["rows"].items():
                    arm, budget = key.split("_")
                    results.append(dict(
                        split=split, domain=domain, seed=seed, budget=int(budget), arm=arm, **scores,
                        test_images=len(test), real_labeled_train_images=SOURCE_TRAIN + int(budget),
                        pseudo_count=case["pseudo_count_at_1560"] if arm == "propagation" else 0,
                    ))
            case = validate_case(out / split / domain / "full", truth[test], lambda marker: {"fixed_full": marker["metrics"]})
            assert case["budget"] == len(pool)
            results.append(dict(
                split=split, domain=domain, seed=None, budget=len(pool), arm="full", **case["metrics"],
                test_images=len(test), real_labeled_train_images=SOURCE_TRAIN + len(pool), pseudo_count=0,
            ))
    assert len(results) == 60
    assert sum(r["arm"] == "full" for r in results) == 6
    return past, results, elapsed


def average(rows):
    return {m: mean(r[m] for r in rows) for m in ("accuracy", "macro_recall")}


def selection(rows, budget, domain=None, arm="fixed"):
    return [r for r in rows if (r["budget"] == budget or budget == "full") and r["arm"] == arm
            and (domain is None or r["domain"] == domain)]


def summarize(past, results):
    rows = past + results
    overall = {b: average(selection(rows, b)) for b in PAST_BUDGETS + NEXT_BUDGETS}
    overall["full"] = average(selection(rows, "full", arm="full"))
    domains = {
        d: {b: average(selection(rows, b, domain=d)) for b in PAST_BUDGETS + NEXT_BUDGETS}
        for d in DOMAINS
    }
    for d in domains:
        full = selection(rows, "full", d, "full")
        assert len(full) == 2 and len({r["budget"] for r in full}) == 1
        domains[d]["full"] = dict(average(full), budget=full[0]["budget"])
    fixed = {(r["split"], r["domain"], r["seed"]): r for r in selection(rows, 1560)}
    propagated = {(r["split"], r["domain"], r["seed"]): r for r in selection(rows, 1560, arm="propagation")}
    assert fixed.keys() == propagated.keys() and len(fixed) == 18
    changes = [propagated[k]["accuracy"] - row["accuracy"] for k, row in fixed.items()]
    macro = [propagated[k]["macro_recall"] - row["macro_recall"] for k, row in fixed.items()]
    propagation = dict(
        fixed=overall[1560]["accuracy"], propagated=average(propagated.values())["accuracy"],
        delta=mean(changes), macro_delta=mean(macro),
        wins=sum(v > 1e-12 for v in changes), ties=sum(abs(v) <= 1e-12 for v in changes),
        losses=sum(v < -1e-12 for v in changes),
        mean_pseudo_count=mean(r["pseudo_count"] for r in propagated.values()),
    )
    return dict(overall=overall, domains=domains, propagation=propagation)


def write_report(out, summary, elapsed):
    overall, groups, prop = summary["overall"], summary["domains"], summary["propagation"]
    text = [
        "# Office-Home 标注预算扩展与全量训练参照", "",
        "沿用原来的商品图源域、两套划分、测试集和冻结 So400m 特征。从已保存的 1,040 张真标签继续使用 SigLIP 2 Base 可靠性规则，每轮再揭示 65 张，累计达到 1,300 与 1,560 张。每域各用三个种子。额外加入每个域全量候选训练图的参照，每套划分拟合一次，共 6 个全量模型。测试图片保持隔离。", "",
        "## 多用真标签之后的三域结果", "",
        "| 每域真实标签预算 | 单个模型使用的真实标签总数（含源域） | 三域平均准确率 | 三域宏平均召回率 |",
        "|---|---:|---:|---:|",
    ]
    for budget, score in overall.items():
        label = f"{budget:,} 张" if isinstance(budget, int) else "各域全部候选图"
        training = f"{SOURCE_TRAIN + budget:,}" if isinstance(budget, int) else "5,693–7,321"
        text.append(f"| {label} | {training} | {score['accuracy']:.2%} | {score['macro_recall']:.2%} |")
    text += [
        "", "共同预算点按 18 个条件等权平均，全量结果按两个划分的六个域条件等权平均。全量训练每个域实际使用的标签数见下表。", "",
        "| 目标域 | 1,040 张 | 1,300 张 | 1,560 张 | 各域全量 | 全量较 1,040 张变化（百分点） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for domain, label in DOMAINS.items():
        by_budget = groups[domain]
        full = by_budget["full"]
        values = " | ".join(f"{by_budget[b]['accuracy']:.2%}" for b in (1040, *NEXT_BUDGETS))
        delta = 100 * (full["accuracy"] - by_budget[1040]["accuracy"])
        text.append(f"| {label} | {values} | {full['accuracy']:.2%}（{full['budget']:,} 张） | {delta:+.2f} |")
    text += [
        "", "差值按未舍入结果计算。全量条件为使用全部可训练真标签的参照，模型分数仍可能随划分波动。", "",
        "## 1,560 张时的近邻传播", "",
        f"同一批真标签下，只用真标签为 {prop['fixed']:.2%}，加入近邻传播为 {prop['propagated']:.2%}，"
        f"平均变化 {100 * prop['delta']:+.2f} 个百分点，{prop['wins']} 组提高、{prop['ties']} 组持平、{prop['losses']} 组下降。"
        f"每组平均额外纳入 {prop['mean_pseudo_count']:.1f} 张伪标签图。", "",
        "## 运行与核验", "",
        "两套划分共 18 条延长后的选样记录。1,040 张时均逐图匹配上一轮只用真标签的预测。"
        "独立复算了 54 个续跑结果和 6 个全量模型的准确率、宏平均召回率及预测文件哈希。", "",
        f"复用特征缓存，两套划分并行。各自用时 {elapsed['original']/60:.1f} 分钟与 {elapsed['20261217']/60:.1f} 分钟，含读取缓存、"
        "续选样本、重新拟合、建图和全量参照训练。", "",
        "[逐条件数据](saturation_metrics.csv) · [分域学习曲线](saturation_curve.png)", "",
    ]
    (out / "REPORT.md").write_text("\n".join(text), encoding="utf-8")


def plot(out, summary):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(ncols=3, figsize=(12, 4.35), dpi=170, sharey=True)
    for ax, (domain, name) in zip(axes, DOMAINS.items()):
        data = summary["domains"][domain]
        budgets = PAST_BUDGETS + NEXT_BUDGETS
        scores = [data[b]["accuracy"] for b in budgets]
        full = data["full"]
        ax.plot(budgets, scores, color="#196a94", marker="o", lw=2)
        ax.plot([1560, full["budget"]], [scores[-1], full["accuracy"]], color="#5a7f78", lw=1.8, ls="--")
        ax.scatter(full["budget"], full["accuracy"], color="#0d806e", zorder=4, s=43, marker="D")
        ax.set_title(name, loc="left", weight="bold", color="#142c44")
        ax.set(xticks=[520, 1040, 1560, full["budget"]])
        ax.tick_params(axis="x", labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.grid(axis="y", alpha=.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("测试准确率")
    fig.suptitle("真实标签增多时，各目标域的识别准确率", x=.08, y=.98, ha="left", weight="bold", color="#142c44")
    fig.supxlabel("每个目标域的真实标注图片数（张）", y=.09, fontsize=10)
    fig.text(.08,.025,"圆点为共同标注预算，菱形为各域使用全部候选训练图的结果。所有点均使用相同的测试协议。", fontsize=9, color="#496277")
    fig.tight_layout(rect=(0,.125,1,.92))
    fig.savefig(out / "saturation_curve.png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous, results, elapsed = audit(args.repo, args.previous, args.output)
    summary = summarize(previous, results)
    with (args.output / "saturation_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.output / "saturation_summary.json").write_text(
        json.dumps(dict(summary, worker_seconds=elapsed), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    write_report(args.output, summary, elapsed)
    plot(args.output, summary)
    print("Verified 54 extended predictions and 6 full-target predictions.")


if __name__ == "__main__":
    main()
