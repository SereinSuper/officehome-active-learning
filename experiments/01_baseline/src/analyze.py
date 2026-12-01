"""Aggregate the locked experiment, independently verify metrics, and export figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, ImageDraw

from prepare import atomic_json


MAIN_METHODS = ["random", "entropy", "diversity", "combined", "explore20"]
NAMES = {
    "random": "Random", "entropy": "Entropy", "diversity": "Diversity",
    "combined": "Entropy + diversity", "explore20": "Coverage exploration 20%",
    "explore40": "Coverage exploration 40%", "random_explore20": "Random exploration 20%",
}
COLORS = ["#8a929b", "#3178ac", "#bf8c2c", "#7857a3", "#d35444"]


def read_runs(root):
    runs = {}
    for path in sorted((root / "runs").glob("*/*/*/metrics.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) != 9:
            raise ValueError(f"Incomplete run: {path}")
        first = rows[0]
        key = (first["domain"], first["method"], first["seed"])
        seen = set()
        for index, row in enumerate(rows):
            assert row["round"] == index and row["budget"] == 65 * index
            new = set(row["selected_ids"])
            assert not seen.intersection(new)
            assert len(new) == (65 if index else 0)
            seen.update(new)
            saved = np.load(path.parent / f"round_{index:02d}.npz")
            assert np.array_equal(np.sort(saved["labeled_ids"]), np.sort(list(seen)))
        runs[key] = rows
    if len(runs) != 36:
        raise ValueError(f"Expected 36 full runs, found {len(runs)}")
    return runs


def independently_verify(root, manifest, runs):
    labels = np.array([row["label"] for row in manifest["records"]])
    checked = 0
    for (domain, method, seed), rows in runs.items():
        pool_set = set(manifest["splits"][domain]["train"])
        expected_test = manifest["splits"][domain]["test"]
        for row in rows:
            directory = root / "runs" / domain / method / str(seed)
            data = np.load(directory / f"round_{row['round']:02d}.npz")
            assert data["test_ids"].tolist() == expected_test
            assert set(data["labeled_ids"]).issubset(pool_set)
            truth = labels[data["test_ids"]]
            predicted = data["probabilities"].argmax(axis=1)
            accuracy = float((truth == predicted).mean())
            recalls = [(predicted[truth == label] == label).mean() for label in range(65)]
            assert abs(accuracy - row["accuracy"]) < 1e-12
            assert abs(float(np.mean(recalls)) - row["macro_recall"]) < 1e-12
            checked += 1
    return checked


def make_montage(records, ids, image_root, destination, columns=5, captions=None):
    tile_width, tile_height = 240, 200
    rows = (len(ids) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_width, rows * tile_height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    for position, index in enumerate(ids):
        record = records[int(index)]
        with Image.open(image_root / record["path"]) as image:
            thumbnail = ImageOps.contain(image.convert("RGB"), (tile_width-16, tile_height-44))
        x = (position % columns) * tile_width
        y = (position // columns) * tile_height
        canvas.paste(thumbnail, (x+(tile_width-thumbnail.width)//2, y+6))
        text = captions[position] if captions else f'{record["domain"]}: {record["class_name"]}'
        draw.text((x+8, y+tile_height-34), text[:34], fill="#1c2f40")
    canvas.save(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    atomic_json(root / "dataset_manifest.json", manifest)
    atomic_json(root / "feature_extraction.json", json.loads(
        (args.cache / "features_complete.json").read_text(encoding="utf-8")))
    atomic_json(root / "dataset_audit.json", manifest["audit"])
    atomic_json(root / "class_names.json", manifest["classes"])
    atomic_json(root / "splits.json", manifest["splits"])
    runs = read_runs(root)
    checked = independently_verify(root, manifest, runs)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    budgets = np.arange(9) * 65
    summaries = {}
    csv_rows = []
    for domain in ["Real", "Clipart"]:
        summaries[domain] = {}
        fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
        for method, color in zip(MAIN_METHODS, COLORS):
            group = [runs[(domain, method, seed)] for seed in [11, 22, 33]]
            values = np.array([[row["accuracy"] for row in rows] for rows in group])
            macro = np.array([[row["macro_recall"] for row in rows] for rows in group])
            areas = np.trapezoid(values, x=budgets, axis=1) / budgets[-1]
            entry = {
                "accuracy_mean": values.mean(axis=0).tolist(),
                "accuracy_std": values.std(axis=0, ddof=1).tolist(),
                "macro_recall_mean": macro.mean(axis=0).tolist(),
                "auc_mean": float(areas.mean()), "auc_std": float(areas.std(ddof=1)),
                "final_by_seed": values[:, -1].tolist(),
                "mean_query_seconds": float(np.mean([row["query_seconds"] for rows in group for row in rows[1:]])),
                "mean_training_seconds": float(np.mean([row["training_seconds"] for rows in group for row in rows[1:]])),
            }
            summaries[domain][method] = entry
            mean = values.mean(axis=0) * 100
            sd = values.std(axis=0, ddof=1) * 100
            ax.plot(budgets, mean, label=NAMES[method], color=color, marker="o", markersize=3)
            ax.fill_between(budgets, mean-sd, mean+sd, color=color, alpha=0.10)
            for index, budget in enumerate(budgets):
                csv_rows.append({"domain": domain, "method": method, "budget": budget,
                                 "accuracy_mean": entry["accuracy_mean"][index],
                                 "accuracy_std": entry["accuracy_std"][index],
                                 "macro_recall_mean": entry["macro_recall_mean"][index]})
        ax.set(xlabel="Newly labeled target images", ylabel="Target test accuracy (%)",
               title=f"Product → {domain} | mean ± sample SD, 3 paired seeds")
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(alpha=0.15)
        fig.savefig(figures / f"learning_curve_{domain}.png", dpi=180)
        plt.close(fig)
    with (root / "budget_metrics.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=csv_rows[0])
        writer.writeheader()
        writer.writerows(csv_rows)
    ablations = ["combined", "explore20", "explore40", "random_explore20"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    ablation_summary = {}
    for method in ablations:
        values = np.array([[row["accuracy"] for row in runs[("Real", method, seed)]]
                           for seed in [11, 22, 33]])
        ax.plot(budgets, values.mean(axis=0)*100, marker="o", markersize=3, label=NAMES[method])
        ablation_summary[method] = {
            "accuracy_mean": values.mean(axis=0).tolist(),
            "accuracy_std": values.std(axis=0, ddof=1).tolist(),
            "auc_mean": float((np.trapezoid(values, x=budgets, axis=1)/520).mean()),
            "final_by_seed": values[:, -1].tolist(),
        }
    ax.set(xlabel="Newly labeled target images", ylabel="Target test accuracy (%)",
           title="Product → Real | exploration ablation")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.15)
    fig.savefig(figures / "exploration_ablation.png", dpi=180)
    plt.close(fig)
    paired = {}
    for domain in ["Real", "Clipart"]:
        paired[domain] = {}
        proposed = np.array(summaries[domain]["explore20"]["final_by_seed"])
        for reference in ["random", "combined"]:
            baseline = np.array(summaries[domain][reference]["final_by_seed"])
            paired[domain][reference] = ((proposed-baseline)*100).tolist()
    diagnostics = {}
    feature_values = np.load(args.cache / "features.npy")
    for method in MAIN_METHODS + ["explore40", "random_explore20"]:
        group = [runs[("Real", method, seed)] for seed in [11, 22, 33]]
        fractions = []
        error_fractions = []
        confidence_means = []
        first_coverage = []
        final_coverage = []
        similarities = []
        for rows in group:
            covered = set()
            for row in rows[1:]:
                predicted = np.array(row["pre_predictions"])
                confidence = np.array(row["pre_confidences"])
                truth = np.array(row["selected_labels"])
                fractions.append(float(((predicted != truth) & (confidence >= 0.8)).mean()))
                error_fractions.append(float((predicted != truth).mean()))
                confidence_means.append(float(confidence.mean()))
                covered.update(truth.tolist())
                if row["round"] == 1:
                    first_coverage.append(len(covered))
                batch_features = feature_values[row["selected_ids"]]
                similarity = batch_features @ batch_features.T
                np.fill_diagonal(similarity, -np.inf)
                similarities.append(float(similarity.max(axis=1).mean()))
            final_coverage.append(len(covered))
        diagnostics[method] = {
            "selected_high_confidence_error_fraction": float(np.mean(fractions)),
            "selected_error_fraction": float(np.mean(error_fractions)),
            "mean_selected_confidence": float(np.mean(confidence_means)),
            "mean_classes_covered_round1": float(np.mean(first_coverage)),
            "mean_classes_covered_round8": float(np.mean(final_coverage)),
            "mean_within_batch_max_cosine": float(np.mean(similarities)),
        }
    # Paired per-class changes, computed independently from saved predictions.
    labels = np.array([row["label"] for row in manifest["records"]])
    class_recalls = {}
    for method in ["random", "explore20"]:
        values = []
        for seed in [11, 22, 33]:
            saved = np.load(root / "runs" / "Real" / method / str(seed) / "round_08.npz")
            truth = labels[saved["test_ids"]]
            predicted = saved["probabilities"].argmax(axis=1)
            values.append([(predicted[truth == c] == c).mean() for c in range(65)])
        class_recalls[method] = np.mean(values, axis=0)
    differences = (class_recalls["explore20"] - class_recalls["random"])*100
    ordering = np.argsort(differences)
    selected_classes = np.concatenate((ordering[:8], ordering[-8:]))
    fig, ax = plt.subplots(figsize=(8.8, 5.5), layout="constrained")
    ax.barh(np.arange(len(selected_classes)), differences[selected_classes],
            color=["#d35444" if value < 0 else "#3178ac" for value in differences[selected_classes]])
    ax.set_yticks(np.arange(len(selected_classes)),
                  [manifest["classes"][int(index)] for index in selected_classes], fontsize=11)
    ax.axvline(0, color="#455464", linewidth=0.8)
    ax.set(xlabel="Recall change (percentage points)", title="Real, budget 520 | explore20 minus random")
    fig.savefig(figures / "per_class_changes.png", dpi=180)
    plt.close(fig)
    records = manifest["records"]
    examples = []
    for domain in ["Product", "Real", "Clipart"]:
        for category in ["Chair", "Mug", "Keyboard", "Backpack", "Lamp_Shade"]:
            options = [row["id"] for row in records if row["domain"] == domain and row["class_name"] == category]
            if not options:
                options = [row["id"] for row in records if row["domain"] == domain]
            examples.append(options[0])
    make_montage(records, examples, args.images, figures / "domain_examples.jpg")
    chosen = []
    captions = []
    for method in MAIN_METHODS:
        row = runs[("Real", method, 11)][1]
        for position in [0, 16, 32, 48, 64]:
            index = row["selected_ids"][position]
            chosen.append(index)
            suffix = " [explore]" if method == "explore20" and position >= 52 else ""
            captions.append(f'{method}: {records[index]["class_name"]}{suffix}')
    make_montage(records, chosen, args.images, figures / "selected_images.jpg", captions=captions)
    initial = np.load(root / "runs" / "Real" / "random" / "11" / "round_00.npz")
    final = np.load(root / "runs" / "Real" / "explore20" / "11" / "round_08.npz")
    truth = labels[initial["test_ids"]]
    predicted = initial["probabilities"].argmax(axis=1)
    confidence = initial["probabilities"].max(axis=1)
    wrong = np.flatnonzero(predicted != truth)
    wrong = wrong[np.argsort(-confidence[wrong])][:10]
    captions = []
    case_records = []
    for position in wrong:
        index = int(initial["test_ids"][position])
        new_prediction = int(final["probabilities"][position].argmax())
        case_records.append({
            "id": index, "true": manifest["classes"][int(truth[position])],
            "initial_prediction": manifest["classes"][int(predicted[position])],
            "initial_confidence": float(confidence[position]),
            "final_prediction": manifest["classes"][new_prediction],
        })
        captions.append(f'{manifest["classes"][int(truth[position])]} / {manifest["classes"][int(predicted[position])]}')
    make_montage(records, initial["test_ids"][wrong], args.images,
                 figures / "confident_errors.jpg", captions=captions)
    summary = {
        "main": summaries, "ablation": ablation_summary, "paired_final_differences_pp": paired,
        "diagnostics": diagnostics, "confident_error_cases": case_records,
        "verification": {"rounds_checked": checked, "runs_checked": len(runs),
                         "metrics_recomputed_from_saved_predictions": True},
        "split_counts": {domain: {key: len(value) for key, value in part.items()}
                         for domain, part in manifest["splits"].items()},
        "total_training_seconds_logged": float(sum(row["training_seconds"] for rows in runs.values() for row in rows)),
        "total_query_seconds_logged": float(sum(row["query_seconds"] for rows in runs.values() for row in rows)),
    }
    atomic_json(root / "summary.json", summary)
    print("analysis and independent verification complete", summary["verification"], flush=True)


if __name__ == "__main__":
    main()
