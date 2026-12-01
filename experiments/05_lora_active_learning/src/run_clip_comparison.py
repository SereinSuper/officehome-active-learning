"""Source-validated matched frozen ResNet/CLIP active learning and CLIP zero shot."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from prepare import atomic_json as _atomic_json
from strategies import select_batch, entropy

METHODS = {"random": {"method": "random"}, "combined": {"method": "combined"},
           "explore20": {"method": "explore", "exploration_fraction": .2}}


def atomic_json(path, value):
    for attempt in range(12):
        try:
            return _atomic_json(path, value)
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.05 * 2 ** attempt, 1.0))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(probabilities, truth):
    predicted = probabilities.argmax(axis=1)
    return {"accuracy": float(np.mean(predicted == truth)),
            "macro_recall": float(np.mean([(predicted[truth == c] == c).mean() for c in range(65)]))}


def save_model(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, partial)
    for attempt in range(12):
        try:
            partial.replace(path)
            break
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.05 * 2 ** attempt, 1.0))


class Trainer:
    def __init__(self, features, labels):
        self.features = torch.as_tensor(features, dtype=torch.float32, device="cuda")
        self.labels = torch.as_tensor(labels, dtype=torch.long, device="cuda")

    def fit(self, source, labeled, seed, config):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = torch.nn.Linear(512, 65).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                     weight_decay=config["regularization"])
        source = torch.as_tensor(source, dtype=torch.long, device="cuda")
        target = torch.as_tensor(labeled, dtype=torch.long, device="cuda")
        started = time.perf_counter()
        for _ in range(config["epochs"]):
            optimizer.zero_grad(set_to_none=True)
            source_loss = torch.nn.functional.cross_entropy(model(self.features[source]), self.labels[source])
            loss = source_loss
            if len(target):
                target_loss = torch.nn.functional.cross_entropy(model(self.features[target]), self.labels[target])
                loss = .5 * source_loss + .5 * target_loss
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        return model.eval(), time.perf_counter()-started

    def predict(self, model, ids):
        with torch.inference_mode():
            return torch.softmax(model(self.features[ids]), dim=1).cpu().numpy()


def protocol_for(args, base, manifest):
    return {"date": "2026-11-30", "splits": base["splits"],
        "methods": list(METHODS), "seeds": [11, 22, 33], "query_size": 65, "rounds": 8,
        "backbones": ["resnet18", "clip_vit_b32"], "classifier": "FP32 Linear(512,65), full-batch Adam",
        "source_validation_grid": [{"lr": lr, "epochs": epochs, "regularization": .0001}
                                   for lr in [.01, .03] for epochs in [100, 200]],
        "selection": "Product validation accuracy, tie by validation NLL; seed 11 for common search",
        "training": "Independent classifier initialized with the paired seed at every budget; frozen encoders",
        "augmentation": "One deterministic model-specific evaluation crop; no training augmentation for either encoder",
        "loss": ".5 mean source CE + .5 mean labeled-target CE; source CE only at budget zero",
        "domains": ["Real", "Clipart", "Art"], "zero_shot_prompt": "a photo of a {class_name}." ,
        "historical_test_use": "All three target test sets have been evaluated in the previous ResNet study. "
          "This is a frozen protocol extension on those splits, not a new independent test set.",
        "comparison_scope": "Pretraining data, objective, architecture, inference precision, and model-specific "
          "preprocessing differ; classifier training rules, pool/test IDs and query budgets are matched.",
        "manifest_sha256": sha(args.base_cache / "manifest.json"),
        "feature_sha256": {"resnet18": sha(args.base_cache / "features.npy"),
                           "clip_vit_b32": sha(args.clip_cache / "clip_features.npy")},
        "clip_source": json.loads((args.clip_cache / "download_provenance.json").read_text()),
        "code_sha256": {name: sha(Path(__file__).with_name(name)) for name in
                        ["run_clip_comparison.py", "prepare_clip.py", "strategies.py"]},
        "environment": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)},
    }


def execute(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    limits = threadpool_limits(limits=4)
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    previous = json.loads((args.base_results / "protocol.json").read_text())
    labels = np.array([row["label"] for row in manifest["records"]])
    protocol = protocol_for(args, previous, manifest)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists():
        assert json.loads(protocol_file.read_text()) == protocol, "Use a new output directory for a changed protocol"
    else:
        atomic_json(protocol_file, protocol)
    if (args.output / "execution_complete.json").exists():
        print("CLIP comparison already complete; original records retained", flush=True)
        return
    started = time.perf_counter()
    source = np.array(protocol["splits"]["Product"]["train"])
    validation = np.array(protocol["splits"]["Product"]["test"])
    for backbone, feature_file in [("resnet18", args.base_cache / "features.npy"),
                                   ("clip_vit_b32", args.clip_cache / "clip_features.npy")]:
        features = np.load(feature_file)
        assert features.shape == (len(labels),512) and np.isfinite(features).all()
        assert np.allclose(np.linalg.norm(features, axis=1),1,atol=2e-6)
        trainer = Trainer(features, labels)
        config_file = args.output / "source" / backbone / "selected_config.json"
        if config_file.exists():
            config = json.loads(config_file.read_text())
        else:
            trials = []
            for candidate in protocol["source_validation_grid"]:
                model, seconds = trainer.fit(source, [], 11, candidate)
                p = trainer.predict(model, validation)
                nll = float(-np.log(np.clip(p[np.arange(len(validation)), labels[validation]],1e-12,1)).mean())
                trials.append({**candidate, "source_validation_accuracy": score(p,labels[validation])["accuracy"],
                               "source_validation_nll": nll, "seconds": seconds})
            chosen = min(trials, key=lambda row:(-row["source_validation_accuracy"],row["source_validation_nll"]))
            config = {**chosen, "trials": trials}
            atomic_json(config_file, config)
            print(f"Source-only hyperparameter search ready: {backbone}", flush=True)
        for seed in protocol["seeds"]:
            initial, source_seconds = trainer.fit(source, [], seed, config)
            source_checkpoint = args.checkpoints / "source" / backbone / str(seed) / "head.pt"
            save_model(source_checkpoint, initial)
            for domain in protocol["domains"]:
                test = np.array(protocol["splits"][domain]["test"])
                for method in protocol["methods"]:
                    directory = args.output / "runs" / backbone / domain / method / str(seed)
                    directory.mkdir(parents=True, exist_ok=True)
                    metadata = directory / "metrics.json"
                    rows = json.loads(metadata.read_text()) if metadata.exists() else []
                    if len(rows) == 9:
                        continue
                    rng = np.random.default_rng(seed)
                    labeled = np.array([], dtype=np.int64)
                    pool = np.array(protocol["splits"][domain]["train"])
                    model = initial
                    if rows:
                        labeled = np.concatenate([np.asarray(row["selected_ids"], dtype=np.int64) for row in rows])
                        pool = pool[~np.isin(pool,labeled)]
                        rng.bit_generator.state = rows[-1]["rng_state"]
                        if len(labeled):
                            model, _ = trainer.fit(source, labeled, seed, config)
                    for round_index in range(len(rows),9):
                        point_started = time.perf_counter()
                        selected = np.array([],dtype=np.int64)
                        query_seconds = train_seconds = 0.
                        pre = np.empty((0,65),dtype=np.float32)
                        if round_index:
                            query_started = time.perf_counter()
                            p = trainer.predict(model,pool)
                            selected = select_batch(**METHODS[method],features=features,pool=pool,
                                labeled=labeled,probabilities=p,size=65,rng=rng)
                            pre = p[np.searchsorted(pool,selected)]
                            query_seconds = time.perf_counter()-query_started
                            assert len(set(selected)) == 65 and set(selected).issubset(pool)
                            labeled = np.concatenate((labeled,selected))
                            pool = pool[~np.isin(pool,selected)]
                            model, train_seconds = trainer.fit(source,labeled,seed,config)
                        p_test = trainer.predict(model,test)
                        assert len(set(labeled)) == round_index*65 and not set(labeled).intersection(test)
                        np.savez_compressed(directory/f"round_{round_index:02d}.npz",test_ids=test,
                                            labeled_ids=labeled,probabilities=p_test)
                        save_model(args.checkpoints/"runs"/backbone/domain/method/str(seed)/f"round_{round_index:02d}.pt",model)
                        row = {"backbone":backbone,"domain":domain,"method":method,"seed":seed,
                            "round":round_index,"budget":len(labeled),"selected_ids":selected.tolist(),
                            "selected_labels":labels[selected].tolist(),"pre_predictions":pre.argmax(axis=1).tolist(),
                            "pre_confidences":pre.max(axis=1).astype(float).tolist(),
                            "selected_entropies":entropy(pre).astype(float).tolist(),
                            "rng_state":rng.bit_generator.state,"training_seconds":train_seconds,
                            "query_seconds":query_seconds,"wall_seconds":time.perf_counter()-point_started,
                            **score(p_test,labels[test])}
                        rows.append(row)
                        atomic_json(metadata,rows)
                    atomic_json(args.output/"progress.json", {"backbone":backbone,"domain":domain,
                                "method":method,"seed":seed,"completed_budget":520})
                    print(f"Frozen run done: {backbone} {domain} {method} seed={seed}",flush=True)
        if backbone == "clip_vit_b32":
            text = np.load(args.clip_cache/"clip_text_features.npy")
            scale = json.loads((args.clip_cache/"features_complete.json").read_text())["zero_shot_logit_scale"]
            for domain in protocol["domains"]:
                test = np.array(protocol["splits"][domain]["test"])
                with torch.inference_mode():
                    p = torch.softmax(trainer.features[test]@torch.tensor(text.T,device="cuda")*scale,dim=1).cpu().numpy()
                destination = args.output/"zero_shot"/domain
                destination.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(destination/"predictions.npz",test_ids=test,probabilities=p)
                atomic_json(destination/"metrics.json",{"domain":domain,"target_training_labels":0,
                    "source_training_labels":0,"prompts_fixed_before_evaluation":True,**score(p,labels[test])})
        del trainer
        torch.cuda.empty_cache()
    atomic_json(args.output/"execution_complete.json",{"wall_seconds":time.perf_counter()-started,
        "active_runs":54,"budget_points":486,"clip_runs":27,"matched_resnet_runs":27,
        "zero_shot_domains":3,"peak_cuda_allocated_mib":torch.cuda.max_memory_allocated()/1024**2})
    print("All matched frozen and CLIP zero-shot experiments complete",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ["base-cache","base-results","clip-cache","output","checkpoints"]:
        parser.add_argument("--"+flag,type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with FileLock(args.output/".execution.lock",timeout=0):
        execute(args)
