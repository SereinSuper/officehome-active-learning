"""Verify high-budget predictions independently and write a summary and paired CSV."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

DOMAINS = {"Real": "实拍图", "Clipart": "剪贴画", "Art": "艺术图"}
BUDGETS = (520, 780, 1040)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_path(repo):
    cache = repo / "artifacts" / "cache" / "base"
    config = repo / "local_paths.json"
    if config.is_file():
        cache = Path(read(config)["inputs"].get("base_cache", cache))
    return cache / "manifest.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_diff(value):
    return "胜" if value > 1e-12 else "负" if value < -1e-12 else "平"


def aggregate(rows):
    assert rows
    differences = [r["delta"] for r in rows]
    return dict(
        pairs=len(rows), fixed=mean(r["fixed_accuracy"] for r in rows),
        propagation=mean(r["propagation_accuracy"] for r in rows),
        delta=mean(differences), macro_delta=mean(r["macro_delta"] for r in rows),
        win_loss=[sum(classify_diff(value) == label for value in differences) for label in ("胜", "平", "负")],
        pseudo_count=mean(r["pseudo_count"] for r in rows),
        coverage=mean(r["target_class_coverage"] for r in rows),
    )


def audit(repo, output, summary):
    split_data = read(repo / "studies/09_backbone_active_learning/results/protocol.json")
    manifest = manifest_path(repo)
    assert sha(manifest) == split_data["manifest_sha256"]
    truth = np.array([entry["label"] for entry in read(manifest)["records"]])
    conditions = set((s, d, seed) for s in split_data["splits"] for d in DOMAINS for seed in split_data["seeds"])
    old_index = {
        (r["split"], r["domain"], r["seed"], r["arm"]): r
        for r in read(repo / "studies/13_so400m_active/results/metrics.json")
        if r["budget"] == 520 and r["arm"] in {"fixed", "propagation"}
    }
    assert len(summary["cases"]) == len(conditions) == 18 and len(old_index) == 36
    flat = []
    for case in summary["cases"]:
        s, d, seed = case["split"], case["domain"], case["seed"]
        conditions.remove((s, d, seed))
        pool = np.array(split_data["splits"][s][d]["train"])
        test = np.array(split_data["splits"][s][d]["test"])
        labels = np.array(case["queried_ids"])
        assert len(labels) == len(set(labels)) == 1040
        assert np.isin(labels, pool).all() and not np.intersect1d(labels, test).size
        path = output / "cases" / s / d / str(seed) / "predictions.npz"
        assert sha(path) == case["prediction_sha256"]
        assert tuple(r["budget"] for r in case["rows"]) == BUDGETS
        assert case["original_520_exact"]
        with np.load(path) as predictions:
            for row in case["rows"]:
                budget = row["budget"]
                assert row["test_images"] == len(test)
                assert row["target_class_coverage"] == len(set(truth[labels[:budget]]))
                values = {}
                for arm in ("fixed", "propagation"):
                    pred = predictions[f"{arm}_{budget}"]
                    assert pred.shape == test.shape and np.isin(pred, np.arange(65)).all()
                    ok = pred == truth[test]
                    accuracy = float(ok.mean())
                    macro = float(np.mean([ok[truth[test] == cls].mean() for cls in range(65)]))
                    assert abs(accuracy - row[arm]["accuracy"]) < 1e-12
                    assert abs(macro - row[arm]["macro_recall"]) < 1e-12
                    if budget == 520:
                        saved = old_index[(s, d, seed, arm)]
                        assert accuracy == saved["accuracy"] and abs(macro - saved["macro_recall"]) < 1e-12
                    values[f"{arm}_accuracy"] = accuracy
                    values[f"{arm}_macro_recall"] = macro
                flat.append(dict(
                    split=s, domain=d, seed=seed, budget=budget, **values,
                    delta=values["propagation_accuracy"] - values["fixed_accuracy"],
                    macro_delta=values["propagation_macro_recall"] - values["fixed_macro_recall"],
                    pseudo_count=row["pseudo_count"], target_class_coverage=row["target_class_coverage"],
                    test_images=len(test),
                ))
    assert not conditions and len(flat) == 54
    return flat


def render_report(rows, summary):
    all_stats = {b: aggregate([r for r in rows if r["budget"] == b]) for b in BUDGETS}
    grouped = {
        b: {d: aggregate([r for r in rows if r["budget"] == b and r["domain"] == d]) for d in DOMAINS}
        for b in BUDGETS
    }
    split_stats = {
        b: {s: aggregate([r for r in rows if r["budget"] == b and r["split"] == s])
            for s in sorted({r["split"] for r in rows})} for b in BUDGETS
    }
    out = [
        "# Office-Home 高标注预算对照", "",
        "固定原有数据划分、测试集、So400m 特征和传播配置。沿第十一阶段的 SigLIP 2 Base 可靠性选样路径，每轮揭示 65 张真标签。在原有 8 轮之后延长到第 12 和第 16 轮。每个预算点的两组分类器共用相同真标签，一组只用真标签训练，另一组加入筛选后的近邻伪标签。传播结果用于拟合分类器，选样仍由原有规则执行。", "",
        "两个划分、三个目标域和三个种子共 18 个配对条件。固定原始 520 张标签时，两组预测逐图复现。全部 54 个配对预算点均从预测重新计算准确率和宏平均召回率。各预算比较分别聚合 18 个条件。", "",
        "## 三域平均", "",
        "| 每域标注数 | 只用真标签 | 加近邻传播 | 差值（百分点） | 胜／平／负 | 宏平均召回率差值（百分点） |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for b, s in all_stats.items():
        wins = "/".join(map(str, s["win_loss"]))
        out.append(f"| {b:,} | {s['fixed']:.2%} | {s['propagation']:.2%} | {s['delta'] * 100:+.2f} | {wins} | {s['macro_delta'] * 100:+.2f} |")
    out += [
        "", "## 分域变化", "",
        "| 预算 | 目标域 | 准确率差值（百分点） | 胜／平／负 | 平均纳入伪标签数 |",
        "|---:|---|---:|---:|---:|",
    ]
    for b in BUDGETS[1:]:
        for key, name in DOMAINS.items():
            s = grouped[b][key]
            wins = "/".join(map(str, s["win_loss"]))
            out.append(f"| {b:,} | {name} | {100 * s['delta']:+.2f} | {wins} | {s['pseudo_count']:.1f} |")
    out += ["", "## 稳定性与运行用时", ""]
    for b in BUDGETS[1:]:
        s = all_stats[b]
        stable = s["win_loss"][0] >= 12 and all(x["delta"] > 0 for x in split_stats[b].values())
        splits = "，".join(f"{label}为 {100 * split_stats[b][key]['delta']:+.3f} 个百分点"
                           for key, label in (("original", "原始划分"), ("20261217", "第二套划分")))
        out.append(f"- {b:,} 张时，{splits}。按原项目预设，{'达到' if stable else '未达到'}提升稳定标准。")
    out += [
        "", "稳定标准为两套划分平均差值均为正且至少 12 组配对获胜。划分共享原始图片，胜平负表示在这些条件下的一致性。", "",
        f"复用已有图像特征。18 个条件的串行计算耗时合计约 {summary['summed_case_seconds'] / 60:.1f} 分钟，含标签续选、建图、两组分类器拟合及 520 张复核。数据下载和骨干特征提取未计入。", "",
        "[逐条件配对表](paired_results.csv) · [机器可读汇总](paired_summary.json)", "",
    ]
    return "\n".join(out), dict(overall=all_stats, by_domain=grouped, by_split=split_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    summary = read(args.results / "summary.json")
    rows = audit(args.repo, args.results, summary)
    with (args.results / "paired_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    markdown, aggregate_data = render_report(rows, summary)
    (args.results / "paired_summary.json").write_text(json.dumps(aggregate_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.results / "REPORT.md").write_text(markdown, encoding="utf-8")
    print("Verified 18 conditions and 54 pairs against saved predictions and versioned 520-label results.")


if __name__ == "__main__":
    main()
