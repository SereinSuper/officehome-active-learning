"""Verify saved predictions and analyze the predeclared enhanced experiments."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from prepare import atomic_json


METHODS = ["random", "entropy", "diversity", "combined", "explore20"]
NAMES = {
    "random": "Random",
    "entropy": "Entropy",
    "diversity": "Diversity",
    "combined": "Entropy + diversity",
    "explore20": "Coverage exploration 20%",
    "explore40": "Coverage exploration 40%",
    "random_explore20": "Random exploration 20%",
}
COLORS = ["#858d98", "#3279b7", "#ba8e2c", "#805aa3", "#d65342"]


def independently_score(probabilities, labels):
    predicted = probabilities.argmax(axis=1)
    return float((predicted == labels).mean()), float(
        np.mean([(predicted[labels == category] == category).mean() for category in range(65)])
    )


def load_and_verify(results, manifest, protocol):
    labels = np.array([row["label"] for row in manifest["records"]])
    runs = {}
    verified = 0
    for path in sorted((results / "runs").glob("*/*/*/*/metrics.json")):
        rows = json.loads(path.read_text())
        if len(rows) != 9:
            raise ValueError(f"Incomplete run {path}")
        first = rows[0]
        key = (first["mode"], first["domain"], first["method"], first["seed"])
        selected = set()
        expected_test = protocol["splits"][first["domain"]]["test"]
        allowed_pool = set(protocol["splits"][first["domain"]]["train"])
        for round_index, row in enumerate(rows):
            assert row["round"] == round_index and row["budget"] == 65 * round_index
            batch = set(row["selected_ids"])
            assert len(batch) == (65 if round_index else 0)
            assert not selected.intersection(batch)
            selected.update(batch)
            assert selected.issubset(allowed_pool)
            saved = np.load(path.parent / f"round_{round_index:02d}.npz")
            assert saved["test_ids"].tolist() == expected_test
            assert set(saved["labeled_ids"]) == selected
            assert saved["probabilities"].shape == (len(expected_test), 65)
            assert np.isfinite(saved["probabilities"]).all()
            assert np.allclose(saved["probabilities"].sum(axis=1), 1, atol=1e-5)
            truth = labels[saved["test_ids"]]
            accuracy, recall = independently_score(saved["probabilities"], truth)
            assert abs(accuracy - row["accuracy"]) < 1e-12
            assert abs(recall - row["macro_recall"]) < 1e-12
            if round_index:
                assert len(row["epochs"]) == 3
                if first["mode"] == "head":
                    assert row["encoder_relative_l2_change"] == 0
                else:
                    assert row["encoder_relative_l2_change"] > 0
            verified += 1
        runs[key] = rows
    if len(runs) != 84 or verified != 756:
        raise ValueError(f"Expected 84 runs / 756 budgets, found {len(runs)} / {verified}")
    paired_ids = 0
    for domain in ["Real", "Clipart", "Art"]:
        for seed in [11, 22, 33]:
            for a, b in zip(
                runs[("head", domain, "random", seed)], runs[("layer4", domain, "random", seed)]
            ):
                assert a["selected_ids"] == b["selected_ids"]
                paired_ids += 1
    anchors = []
    for path in sorted((results / "full_anchors").glob("*/*/*/metrics.json")):
        row = json.loads(path.read_text())
        saved = np.load(path.parent / "predictions.npz")
        expected_test = protocol["splits"][row["domain"]]["test"]
        assert saved["test_ids"].tolist() == expected_test
        assert saved["probabilities"].shape == (len(expected_test), 65)
        assert np.isfinite(saved["probabilities"]).all()
        assert np.allclose(saved["probabilities"].sum(axis=1), 1, atol=1e-5)
        assert len(set(saved["labeled_ids"])) == row["budget"]
        assert set(saved["labeled_ids"]).issubset(protocol["splits"][row["domain"]]["train"])
        assert row["encoder_relative_l2_change"] > 0 and len(row["epochs"]) == 3
        accuracy, recall = independently_score(saved["probabilities"], labels[saved["test_ids"]])
        assert accuracy == row["accuracy"] and recall == row["macro_recall"]
        reference = np.load(
            results
            / "runs/layer4"
            / row["domain"]
            / "random"
            / str(row["seed"])
            / f"round_{row['budget']//65:02d}.npz"
        )
        assert saved["labeled_ids"].tolist() == reference["labeled_ids"].tolist()
        anchors.append(row)
    assert len(anchors) == 15
    replays = []
    replay_points = 0
    for path in sorted((results / "epoch_diagnostics").glob("*/*/*/metrics.json")):
        row = json.loads(path.read_text())
        assert len(row["rows"]) == 4 and row["main_model_probability_difference"] == 0
        reference = np.load(
            results / "runs/layer4/Real" / row["method"] / str(row["seed"])
            / f"round_{row['budget']//65:02d}.npz"
        )
        for epoch, entry in enumerate(row["rows"]):
            saved = np.load(path.parent / f"epoch_{epoch}.npz")
            assert entry["epoch"] == epoch
            assert np.array_equal(saved["test_ids"], reference["test_ids"])
            assert np.array_equal(saved["labeled_ids"], reference["labeled_ids"])
            assert saved["probabilities"].shape == reference["probabilities"].shape
            assert np.isfinite(saved["probabilities"]).all()
            assert np.allclose(saved["probabilities"].sum(axis=1), 1, atol=1e-5)
            accuracy, recall = independently_score(saved["probabilities"], labels[saved["test_ids"]])
            assert accuracy == entry["accuracy"] and recall == entry["macro_recall"]
            if epoch == 3:
                assert np.array_equal(saved["probabilities"], reference["probabilities"])
            replay_points += 1
        replays.append(row)
    assert len(replays) == 18 and replay_points == 72
    return (
        runs,
        anchors,
        replays,
        {
            "active_runs": len(runs),
            "active_budget_points": verified,
            "full_network_anchors": len(anchors),
            "identical_random_acquisition_budget_points": paired_ids,
            "exact_epoch_replays": len(replays),
            "diagnostic_epoch_points": replay_points,
            "metric_recomputation_passed": True,
            "nonzero_backbone_updates_verified": True,
        },
    )


def summarize_group(group):
    accuracy = np.array([[row["accuracy"] for row in rows] for rows in group])
    macro = np.array([[row["macro_recall"] for row in rows] for rows in group])
    budgets = np.arange(9) * 65
    areas = np.trapezoid(accuracy, x=budgets, axis=1) / 520
    return {
        "accuracy_mean": accuracy.mean(axis=0).tolist(),
        "accuracy_std": accuracy.std(axis=0, ddof=1).tolist(),
        "macro_recall_mean": macro.mean(axis=0).tolist(),
        "final_by_seed": accuracy[:, -1].tolist(),
        "auc_mean": float(areas.mean()),
        "auc_std": float(areas.std(ddof=1)),
        "mean_training_seconds": float(
            np.mean([r["training_seconds"] for rows in group for r in rows[1:]])
        ),
        "mean_query_seconds": float(
            np.mean([r["query_seconds"] for rows in group for r in rows[1:]])
        ),
        "mean_encoder_change": np.mean(
            [[r["encoder_relative_l2_change"] for r in rows] for rows in group], axis=0
        ).tolist(),
    }


def montage(manifest, ids, captions, images, destination, columns=5):
    width, height = 230, 185
    canvas = Image.new(
        "RGB", (columns * width, ((len(ids) + columns - 1) // columns) * height), "white"
    )
    draw = ImageDraw.Draw(canvas)
    caption_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    for position, (index, caption) in enumerate(zip(ids, captions)):
        with Image.open(images / manifest["records"][int(index)]["path"]) as picture:
            tile = ImageOps.contain(picture.convert("RGB"), (width - 12, height - 70))
        x = (position % columns) * width
        y = (position // columns) * height
        canvas.paste(tile, (x + (width - tile.width) // 2, y + 4))
        draw.multiline_text((x + 6, y + height - 62), caption.replace(": ", "\n"),
                            fill="#26384a", font=caption_font, spacing=1)
    canvas.save(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    results = args.results
    figures = results / "figures"
    figures.mkdir(exist_ok=True)
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    protocol = json.loads((results / "protocol.json").read_text())
    runs, anchors, replays, checks = load_and_verify(results, manifest, protocol)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    budgets = np.arange(9) * 65
    statistics = {}
    csv_rows = []
    for mode in ["head", "layer4"]:
        statistics[mode] = {}
        for domain, methods in protocol["domains"].items():
            statistics[mode][domain] = {}
            for method in methods:
                group = [runs[(mode, domain, method, seed)] for seed in [11, 22, 33]]
                entry = summarize_group(group)
                statistics[mode][domain][method] = entry
                for index, budget in enumerate(budgets):
                    csv_rows.append(
                        {
                            "mode": mode,
                            "domain": domain,
                            "method": method,
                            "budget": budget,
                            "accuracy_mean": entry["accuracy_mean"][index],
                            "accuracy_std": entry["accuracy_std"][index],
                            "macro_recall_mean": entry["macro_recall_mean"][index],
                        }
                    )
    for domain, methods in protocol["domains"].items():
        fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
        baseline = statistics["head"][domain]["random"]
        ax.plot(
            budgets,
            np.array(baseline["accuracy_mean"]) * 100,
            color="#333b44",
            linestyle="--",
            linewidth=1.8,
            label="Head-only / random",
        )
        for method in methods:
            entry = statistics["layer4"][domain][method]
            mean = np.array(entry["accuracy_mean"]) * 100
            sd = np.array(entry["accuracy_std"]) * 100
            color = COLORS[METHODS.index(method)]
            ax.plot(budgets, mean, marker="o", markersize=3, color=color, label=NAMES[method])
            ax.fill_between(budgets, mean - sd, mean + sd, color=color, alpha=0.10)
        ax.set(
            xlabel="Newly labeled target images",
            ylabel="Target test accuracy (%)",
            title=f"Product → {domain} | Layer4 fine-tuning, 3 paired seeds",
        )
        ax.legend(fontsize=10, loc="upper left" if domain == "Clipart" else "lower right")
        ax.grid(alpha=0.15)
        fig.savefig(figures / f"curve_{domain}.png", dpi=190)
        plt.close(fig)
    ablations = {}
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    for method, color in zip(
        ["combined", "explore20", "explore40", "random_explore20"],
        ["#805aa3", "#d65342", "#3279b7", "#278779"],
    ):
        entry = summarize_group([runs[("layer4", "Real", method, seed)] for seed in [11, 22, 33]])
        ablations[method] = entry
        ax.plot(
            budgets,
            np.array(entry["accuracy_mean"]) * 100,
            marker="o",
            markersize=3,
            label=NAMES[method],
            color=color,
        )
    ax.set(
        xlabel="Newly labeled target images",
        ylabel="Target test accuracy (%)",
        title="Product → Real | exploration ablation under fine-tuning",
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.15)
    fig.savefig(figures / "exploration_ablation.png", dpi=190)
    plt.close(fig)
    capacities = {}
    for domain in ["Real", "Clipart", "Art"]:
        capacities[domain] = {}
        for budget in [260, 520] if domain != "Art" else [520]:
            group = [row for row in anchors if row["domain"] == domain and row["budget"] == budget]
            values = np.array([row["accuracy"] for row in group])
            capacities[domain][str(budget)] = {
                "full_mean": float(values.mean()),
                "full_std": float(values.std(ddof=1)),
                "full_by_seed": values.tolist(),
                "head_mean": statistics["head"][domain]["random"]["accuracy_mean"][budget // 65],
                "layer4_mean": statistics["layer4"][domain]["random"]["accuracy_mean"][
                    budget // 65
                ],
            }
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    positions = np.arange(3)
    width = 0.24
    for shift, mode, color in [
        (-1, "head", "#858d98"),
        (0, "layer4", "#3279b7"),
        (1, "full", "#278779"),
    ]:
        values = [capacities[d]["520"][mode + "_mean"] * 100 for d in ["Real", "Clipart", "Art"]]
        ax.bar(positions + shift * width, values, width, label=mode, color=color)
    ax.set_xticks(positions, ["Real", "Clipart", "Art"])
    ax.set(ylabel="Test accuracy (%)", title="Same random-acquired images | budget 520")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    fig.savefig(figures / "model_capacity.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    epoch_summary = {}
    for ax, budget in zip(axes, [65, 260, 520]):
        epoch_summary[str(budget)] = {}
        for method, color in [("random", "#858d98"), ("explore20", "#d65342")]:
            values = np.array(
                [
                    [r["accuracy"] for r in replay["rows"]]
                    for replay in replays
                    if replay["method"] == method and replay["budget"] == budget
                ]
            )
            mean = values.mean(axis=0) * 100
            sd = values.std(axis=0, ddof=1) * 100
            epoch_summary[str(budget)][method] = {
                "accuracy_mean": values.mean(axis=0).tolist(),
                "accuracy_std": values.std(axis=0, ddof=1).tolist(),
                "training_loss_mean": np.mean([
                    [entry["mean_loss"] for entry in replay["rows"][1:]]
                    for replay in replays if replay["method"] == method and replay["budget"] == budget
                ], axis=0).tolist(),
            }
            ax.plot(range(4), mean, marker="o", color=color, label=NAMES[method])
            ax.fill_between(range(4), mean - sd, mean + sd, color=color, alpha=0.1)
        ax.set(title=f"Budget {budget}", xlabel="Adaptation epochs", ylabel="Test accuracy (%)")
        ax.set_xticks(range(4))
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=9)
    fig.savefig(figures / "epoch_diagnostics.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    for method, color in zip(METHODS, COLORS):
        values = statistics["layer4"]["Real"][method]["mean_encoder_change"]
        ax.plot(budgets, np.array(values) * 100, marker="o", label=NAMES[method], color=color)
    ax.set(
        xlabel="Newly labeled target images",
        ylabel="Relative L2 parameter change (%)",
        title="Trainable backbone change from the shared source checkpoint",
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.15)
    fig.savefig(figures / "encoder_change.png", dpi=190)
    plt.close(fig)
    diagnostics = {}
    for domain, methods in protocol["domains"].items():
        diagnostics[domain] = {}
        for method in methods:
            group = [runs[("layer4", domain, method, seed)] for seed in [11, 22, 33]]
            early_classes = []
            error_rates = []
            confident_errors = []
            last_classes = []
            for rows in group:
                seen = set()
                for row in rows[1:]:
                    truth = np.array(row["selected_labels"])
                    predictions = np.array(row["pre_predictions"])
                    confident = np.array(row["pre_confidences"]) >= 0.8
                    error_rates.append(float((truth != predictions).mean()))
                    confident_errors.append(float(((truth != predictions) & confident).mean()))
                    seen.update(truth.tolist())
                    if row["round"] == 1:
                        early_classes.append(len(seen))
                last_classes.append(len(seen))
            diagnostics[domain][method] = {
                "first_batch_class_coverage": float(np.mean(early_classes)),
                "last_budget_class_coverage": float(np.mean(last_classes)),
                "selected_error_fraction": float(np.mean(error_rates)),
                "selected_high_confidence_error_fraction": float(np.mean(confident_errors)),
            }
    records = manifest["records"]
    ids = []
    captions = []
    for domain in ["Product", "Real", "Clipart", "Art"]:
        for category in ["Chair", "Mug", "Keyboard", "Backpack", "Lamp_Shade"]:
            index = next(
                row["id"]
                for row in records
                if row["domain"] == domain and row["class_name"] == category
            )
            ids.append(index)
            captions.append(f"{domain}: {category}")
    montage(manifest, ids, captions, args.images, figures / "domain_examples.jpg")
    ids = []
    captions = []
    for method in METHODS:
        row = runs[("layer4", "Real", method, 11)][1]
        for position in [0, 16, 32, 48, 64]:
            index = row["selected_ids"][position]
            ids.append(index)
            captions.append(f'{method}: {records[index]["class_name"]}')
    montage(manifest, ids, captions, args.images, figures / "selected_images.jpg")
    paired = {}
    for domain in protocol["domains"]:
        paired[domain] = {}
        primary = np.array(statistics["layer4"][domain]["explore20"]["final_by_seed"])
        for reference in ["random", "combined"]:
            other = np.array(statistics["layer4"][domain][reference]["final_by_seed"])
            paired[domain][reference] = ((primary - other) * 100).tolist()
    with (results / "budget_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_rows[0])
        writer.writeheader()
        writer.writerows(csv_rows)
    atomic_json(
        results / "summary.json",
        {
            "main": statistics,
            "ablation": ablations,
            "capacity": capacities,
            "epochs": epoch_summary,
            "diagnostics": diagnostics,
            "paired_final_differences_pp": paired,
            "verification": checks,
            "counts": {
                domain: {key: len(value) for key, value in parts.items()}
                for domain, parts in protocol["splits"].items()
            },
            "audit": manifest["audit"],
            "benchmark": json.loads((args.cache / "hardware_benchmark.json").read_text()),
            "cache_equivalence_audit": json.loads((results / "cache_equivalence_audit.json").read_text()),
            "execution": json.loads((results / "execution_complete.json").read_text()),
        },
    )
    atomic_json(results / "dataset_manifest.json", manifest)
    print("Enhanced analysis complete", checks, flush=True)


if __name__ == "__main__":
    main()
