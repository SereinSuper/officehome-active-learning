"""Independently verify the frozen-encoder comparison and prepare all tables/plots."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from prepare import atomic_json
from run_clip_comparison import Trainer, sha, score

NAMES = {"random":"Random", "combined":"Entropy + diversity", "explore20":"Coverage exploration 20%"}
COLORS = {"random":"#858d98", "combined":"#805aa3", "explore20":"#d65342"}


def main():
    parser = argparse.ArgumentParser()
    for flag in ["results","base-cache","clip-cache","checkpoints"]:
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--feature-only",action="store_true")
    args = parser.parse_args()
    results = args.results
    protocol = json.loads((results/"protocol.json").read_text())
    manifest = json.loads((args.base_cache/"manifest.json").read_text())
    assert sha(args.base_cache/"manifest.json") == protocol["manifest_sha256"]
    for name, expected in protocol["code_sha256"].items():
        assert sha(Path(__file__).with_name(name)) == expected
    assert sha(args.base_cache/"features.npy") == protocol["feature_sha256"]["resnet18"]
    assert sha(args.clip_cache/"clip_features.npy") == protocol["feature_sha256"]["clip_vit_b32"]
    weight_checked = not args.feature_only
    if weight_checked:
        assert sha(args.clip_cache/"ViT-B-32.pt") == protocol["clip_source"]["weight_sha256"]
    assert (results/"execution_complete.json").exists()
    labels = np.array([row["label"] for row in manifest["records"]])
    budgets = np.arange(9)*65
    runs = {}
    points = 0
    for path in sorted((results/"runs").glob("*/*/*/*/metrics.json")):
        rows = json.loads(path.read_text())
        assert len(rows) == 9
        key = tuple(rows[0][k] for k in ["backbone","domain","method","seed"])
        labeled = []
        allowed = set(protocol["splits"][key[1]]["train"])
        expected_test = protocol["splits"][key[1]]["test"]
        for round_index, row in enumerate(rows):
            selected = row["selected_ids"]
            assert row["round"] == round_index and row["budget"] == round_index*65
            assert len(set(selected)) == (65 if round_index else 0)
            assert not set(selected).intersection(labeled)
            labeled.extend(selected)
            assert set(labeled).issubset(allowed)
            saved = np.load(path.parent/f"round_{round_index:02d}.npz")
            assert saved["test_ids"].tolist() == expected_test
            assert saved["labeled_ids"].tolist() == labeled
            p = saved["probabilities"]
            assert p.shape == (len(expected_test),65) and np.isfinite(p).all()
            assert np.allclose(p.sum(axis=1),1,atol=1e-5)
            for metric, value in score(p,labels[saved["test_ids"]]).items():
                assert value == row[metric]
            assert row["selected_labels"] == labels[selected].tolist()
            points += 1
        runs[key] = rows
    assert len(runs) == 54 and points == 486
    paired = 0
    for domain in protocol["domains"]:
        for seed in protocol["seeds"]:
            for a,b in zip(runs[("resnet18",domain,"random",seed)],runs[("clip_vit_b32",domain,"random",seed)]):
                assert a["selected_ids"] == b["selected_ids"]
                paired += 1
            for backbone in protocol["backbones"]:
                reference = None
                for method in protocol["methods"]:
                    path = results/"runs"/backbone/domain/method/str(seed)/"round_00.npz"
                    p = np.load(path)["probabilities"]
                    if reference is None:
                        reference = p
                    else:
                        assert np.array_equal(reference,p)
    zero = {}
    for domain in protocol["domains"]:
        saved = np.load(results/"zero_shot"/domain/"predictions.npz")
        row = json.loads((results/"zero_shot"/domain/"metrics.json").read_text())
        assert saved["test_ids"].tolist() == protocol["splits"][domain]["test"]
        assert saved["probabilities"].shape == (len(saved["test_ids"]),65)
        assert np.isfinite(saved["probabilities"]).all()
        for metric, value in score(saved["probabilities"],labels[saved["test_ids"]]).items():
            assert value == row[metric]
        zero[domain] = row

    # Reload and independently refit representative final classifiers for both encoders.
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    limits = threadpool_limits(limits=4)
    replay_checks = []
    for backbone, path in [("resnet18",args.base_cache/"features.npy"),
                           ("clip_vit_b32",args.clip_cache/"clip_features.npy")]:
        trainer = Trainer(np.load(path),labels)
        config = json.loads((results/"source"/backbone/"selected_config.json").read_text())
        assert len(config["trials"]) == 4
        winner = min(config["trials"],key=lambda row:(-row["source_validation_accuracy"],row["source_validation_nll"]))
        assert all(config[k] == winner[k] for k in winner)
        for domain in protocol["domains"]:
            saved = np.load(results/"runs"/backbone/domain/"random/11/round_08.npz")
            model, _ = trainer.fit(np.array(protocol["splits"]["Product"]["train"]),saved["labeled_ids"],11,config)
            replay = trainer.predict(model,saved["test_ids"])
            assert np.array_equal(replay,saved["probabilities"])
            checkpoint = args.checkpoints/"runs"/backbone/domain/"random/11/round_08.pt"
            loaded = torch.nn.Linear(512,65).cuda()
            loaded.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
            assert np.array_equal(trainer.predict(loaded,saved["test_ids"]),saved["probabilities"])
            replay_checks.append({"backbone":backbone,"domain":domain,"refit_and_reload_max_difference":0.0})
        del trainer
    statistics = {}
    rows_csv = []
    differences = {}
    for backbone in protocol["backbones"]:
        statistics[backbone] = {}
        differences[backbone] = {}
        for domain in protocol["domains"]:
            statistics[backbone][domain] = {}
            for method in protocol["methods"]:
                group = [runs[(backbone,domain,method,seed)] for seed in protocol["seeds"]]
                accuracy = np.array([[r["accuracy"] for r in rows] for rows in group])
                recall = np.array([[r["macro_recall"] for r in rows] for rows in group])
                auc = np.trapezoid(accuracy,x=budgets,axis=1)/520
                statistics[backbone][domain][method] = {
                    "accuracy_mean":accuracy.mean(axis=0).tolist(),
                    "accuracy_std":accuracy.std(axis=0,ddof=1).tolist(),
                    "macro_recall_mean":recall.mean(axis=0).tolist(),
                    "auc_mean":float(auc.mean()),"auc_std":float(auc.std(ddof=1)),
                    "auc_by_seed":auc.tolist(),"final_by_seed":accuracy[:,-1].tolist(),
                    "mean_training_seconds":float(np.mean([r["training_seconds"] for rows in group for r in rows[1:]])),
                    "mean_query_seconds":float(np.mean([r["query_seconds"] for rows in group for r in rows[1:]]))}
                for index,budget in enumerate(budgets):
                    rows_csv.append({"backbone":backbone,"domain":domain,"method":method,"budget":budget,
                        "accuracy_mean":float(accuracy[:,index].mean()),
                        "accuracy_std":float(accuracy[:,index].std(ddof=1)),
                        "macro_recall_mean":float(recall[:,index].mean())})
            proposed = statistics[backbone][domain]["explore20"]
            differences[backbone][domain] = {}
            for method in ["random","combined"]:
                reference = statistics[backbone][domain][method]
                differences[backbone][domain][method] = {
                    "final_pp":((np.array(proposed["final_by_seed"])-reference["final_by_seed"])*100).tolist(),
                    "auc_pp":((np.array(proposed["auc_by_seed"])-reference["auc_by_seed"])*100).tolist()}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
                         "axes.spines.top":False,"axes.spines.right":False})
    figures = results/"figures"
    figures.mkdir(exist_ok=True)
    for domain in protocol["domains"]:
        fig,ax = plt.subplots(figsize=(9.2,5.2),layout="constrained")
        base = statistics["resnet18"][domain]["random"]
        ax.plot(budgets,np.array(base["accuracy_mean"])*100,"--",color="#33495d",label="Frozen ResNet / random")
        for method in protocol["methods"]:
            entry = statistics["clip_vit_b32"][domain][method]
            mean = np.array(entry["accuracy_mean"])*100
            sd = np.array(entry["accuracy_std"])*100
            ax.plot(budgets,mean,marker="o",markersize=3,color=COLORS[method],label="CLIP / "+NAMES[method])
            ax.fill_between(budgets,mean-sd,mean+sd,color=COLORS[method],alpha=.1)
        ax.axhline(zero[domain]["accuracy"]*100,color="#247d8d",linestyle=":",label="CLIP zero shot")
        ax.set(xlabel="Newly labeled target images",ylabel="Target test accuracy (%)",
               title=f"Product to {domain}: frozen encoders, 3 paired seeds")
        ax.legend(fontsize=9,loc="best")
        ax.grid(alpha=.15)
        fig.savefig(figures/f"clip_curve_{domain}.png",dpi=190)
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(9.2,5.2),layout="constrained")
    positions = np.arange(3)
    entries = [
        ("CLIP zero shot",[zero[d]["accuracy"]*100 for d in protocol["domains"]],"#247d8d"),
        ("CLIP source only",[statistics["clip_vit_b32"][d]["random"]["accuracy_mean"][0]*100 for d in protocol["domains"]],"#ba8e2c"),
        ("ResNet random / 520",[statistics["resnet18"][d]["random"]["accuracy_mean"][-1]*100 for d in protocol["domains"]],"#858d98"),
        ("CLIP random / 520",[statistics["clip_vit_b32"][d]["random"]["accuracy_mean"][-1]*100 for d in protocol["domains"]],"#3279b7")]
    for i,(name,values,color) in enumerate(entries):
        ax.bar(positions+(i-1.5)*.19,values,width=.19,label=name,color=color)
    ax.set_xticks(positions,protocol["domains"])
    ax.set(ylabel="Test accuracy (%)",ylim=(0,100),title="Frozen representations and CLIP zero shot")
    ax.legend(fontsize=9,ncol=2,loc="upper center")
    ax.grid(axis="y",alpha=.15)
    fig.savefig(figures/"frozen_representations.png",dpi=190)
    plt.close(fig)
    with (results/"budget_metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows_csv[0])
        writer.writeheader()
        writer.writerows(rows_csv)
    summary = {"main":statistics,"zero_shot":zero,"paired_exploration_differences":differences,
        "source_configs":{b:json.loads((results/"source"/b/"selected_config.json").read_text()) for b in protocol["backbones"]},
        "execution":json.loads((results/"execution_complete.json").read_text()),
        "benchmark":json.loads((args.clip_cache/"hardware_benchmark.json").read_text()),
        "feature_extraction":json.loads((args.clip_cache/"features_complete.json").read_text()),
        "verification":{"runs":54,"budget_points":486,"zero_shot_domains":3,
            "identical_random_budget_points":paired,"independent_metric_recomputation":True,
            "representative_refit_and_checkpoint_reload":replay_checks,
            "frozen_feature_hashes_unchanged":True,
            "official_weight_file_sha256_verified":weight_checked}}
    atomic_json(results/"summary.json",summary)
    print("Frozen CLIP comparison verified: 54 runs, 486 budgets, 3 zero-shot domains, 6 exact replays",flush=True)


if __name__ == "__main__":
    main()
