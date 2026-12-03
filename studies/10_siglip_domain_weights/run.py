"""Run fixed-label representation and low-budget training-weight comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import time
import warnings

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from filelock import FileLock
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
REVISION = '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
MODEL_SHA = '612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'
CONFIG_BLOBS = {'config.json': 'c8cd2a20e58a738f44f267ae19f9568ff1095698',
                'preprocessor_config.json': '2e52d8e8492b5c496ae04c37bfa09760469fb18b'}
DOMAINS = ('Real', 'Clipart', 'Art')
BACKBONE_BUDGETS = (65, 130, 260, 520)
WEIGHT_BUDGETS = (65, 130, 195)
BATCH = 16


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def write_array(path, array):
    temp = path.with_suffix('.partial.npy')
    np.save(temp, array)
    temp.replace(path)


def load_context(args):
    archive = ROOT/'studies/09_backbone_active_learning/results'
    old_protocol = read(archive/'protocol.json')
    old_results = read(archive/'summary.json')['results']
    b16 = args.artifact_root/'study09/B16_images.npy'
    assert sha(b16) == old_results['cache']['B16']['array_hashes'][0]
    paths = {'base_cache': args.artifact_root/'cache/base', 'data': args.artifact_root/'data'}
    if args.use_local:
        paths.update({key: Path(value) for key,value in read(ROOT/'local_paths.json')['inputs'].items()})
    manifest = paths['base_cache']/'manifest.json'
    assert sha(manifest)==old_protocol['manifest_sha256']
    records = read(manifest)['records']
    runs = [row for row in old_results['trajectories'] if row['backbone']=='B16' and row['method']=='reliable']
    assert len(runs)==18
    source = np.asarray(old_protocol['splits']['original']['Product']['train'])
    conditions = []
    for row in runs:
        split,domain,seed = (row[key] for key in ('split','domain','seed'))
        mapping = old_protocol['splits'][split][domain]
        test = np.asarray(mapping['test'])
        ids = np.asarray([i for point in row['rows'] for i in point['selected_ids']])
        assert len(set(ids))==len(ids)==520 and set(ids).issubset(mapping['train'])
        assert not set(ids).intersection(test) and not set(source).intersection(test)
        conditions.append(dict(split=split,domain=domain,seed=seed,test=test,ids=ids,prior=row['rows']))
    registration = Path(__file__).with_name('README.md')
    protocol = dict(model='google/siglip2-base-patch16-224', revision=REVISION, weight_sha256=MODEL_SHA,
                    config_git_blobs=CONFIG_BLOBS, backbone_budgets=list(BACKBONE_BUDGETS),
                    weight_schedule={str(b):b/520 for b in WEIGHT_BUDGETS}, feature_batch=BATCH,
                    comparison_manifest_sha256=sha(manifest), clip_features_sha256=sha(b16),
                    selection_protocol_sha256=sha(archive/'protocol.json'),
                    selection_results_sha256=sha(archive/'summary.json'),
                    code_sha256=sha(Path(__file__)), registration_sha256=sha(registration),
                    condition_count=len(conditions))
    return paths,records,source,conditions,b16,protocol


def encode_siglip(model_dir, records, source, paths, out, protocol):
    arrays = out/'siglip_features.npy'
    marker = out/'encoder.json'
    if marker.exists():
        metadata = read(marker)
        assert metadata['features_sha256']==sha(arrays) and metadata['protocol']==protocol
        return np.load(arrays),metadata
    assert model_dir is not None
    weights_path = model_dir/'model.safetensors'
    assert sha(weights_path)==MODEL_SHA
    for name,expected in CONFIG_BLOBS.items():
        contents=(model_dir/name).read_bytes()
        assert hashlib.sha1(f'blob {len(contents)}\0'.encode()+contents).hexdigest()==expected
    from PIL import Image
    from safetensors import safe_open
    import torch
    import transformers
    from transformers import SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    config = SiglipVisionConfig.from_dict(read(model_dir/'config.json')['vision_config'])
    model = SiglipVisionModel(config)
    with safe_open(weights_path, framework='pt', device='cpu') as f:
        visual = {name:f.get_tensor(name) for name in f.keys() if name.startswith('vision_model.')}
        model.load_state_dict(visual,strict=True)
    del visual
    model.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16)
    processor = SiglipImageProcessor.from_pretrained(model_dir,local_files_only=True)

    def load_image(index):
        with Image.open(paths['data']/'images'/records[index]['path']) as image:
            return image.convert('RGB')

    def embed(indices,pool):
        result=[]
        for offset in range(0,len(indices),BATCH):
            images=list(pool.map(load_image,indices[offset:offset+BATCH]))
            x=processor(images=images,return_tensors='pt')['pixel_values'].to(device='cuda',dtype=torch.float16)
            output=model(pixel_values=x).pooler_output
            result.append(torch.nn.functional.normalize(output.float(),dim=1).cpu().numpy())
            if len(indices)>256 and offset%2048==0:
                print(f'SigLIP images {min(offset+BATCH,len(indices))}/{len(indices)}',flush=True)
        torch.cuda.synchronize()
        return np.concatenate(result)

    with ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
        embed(source[:BATCH],pool)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        embed(source[:256],pool)
        benchmark_seconds=time.perf_counter()-start
        memory=torch.cuda.max_memory_allocated()/2**20
        print(f'SigLIP benchmark: 256 images in {benchmark_seconds:.2f}s; {memory:.1f} MiB peak allocated',flush=True)
        start=time.perf_counter()
        features=embed(range(len(records)),pool)
        seconds=time.perf_counter()-start
    assert features.shape==(len(records),config.hidden_size) and np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features,axis=1),1,atol=2e-6)
    write_array(arrays,features)
    metadata=dict(protocol=protocol,features_sha256=sha(arrays),benchmark_seconds=benchmark_seconds,
                  images=len(features),dimensions=features.shape[1],extraction_seconds=seconds,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__)
    write_json(marker,metadata)
    return features,metadata


def fit(features, source, labeled, test, oracle, target_weight):
    ids=np.r_[source,labeled]
    sample_weights=len(ids)*np.r_[np.full(len(source),(1-target_weight)/len(source)),
                                np.full(len(labeled),target_weight/len(labeled))]
    model=LogisticRegression(C=10,solver='lbfgs',max_iter=2000,tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(features[ids],oracle[ids],sample_weight=sample_weights)
    return model.predict(features[test])


def score(pred,truth):
    hits=pred==truth
    counts=np.bincount(truth,minlength=65)
    assert np.all(counts>0)
    return dict(accuracy=float(hits.mean()),macro_recall=float((np.bincount(truth,weights=hits,minlength=65)/counts).mean()))


def predict_case(arm,budget,condition,features,source,oracle,out,audit):
    folder=out/'runs'/condition['split']/condition['domain']/str(condition['seed'])
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{arm}_{budget}.npy'
    test=condition['test']
    weight=budget/520 if arm=='scheduled' else .5
    if audit or not path.exists():
        predicted=fit(features,source,condition['ids'][:budget],test,oracle,weight)
        if audit:
            assert np.array_equal(predicted,np.load(path)),path
        else:
            write_array(path,predicted.astype(np.int16))
    return path


def execute(arms,conditions,out,source,oracle,feature_map,audit=False):
    for condition in conditions:
        for arm,budgets in arms.items():
            for budget in budgets:
                predict_case(arm,budget,condition,feature_map[arm],source,oracle,out,audit)
        print(*(condition[key] for key in ('split','domain','seed')), 'replayed' if audit else 'complete',flush=True)


def summarize(conditions,oracle,out,phase):
    requested = BACKBONE_BUDGETS if phase=='backbone' else WEIGHT_BUDGETS
    challenger = 'siglip' if phase=='backbone' else 'scheduled'
    rows=[]
    for condition in conditions:
        split,domain,seed = (condition[key] for key in ('split','domain','seed'))
        folder=out/'runs'/split/domain/str(seed)
        test=condition['test']; truth=oracle[test]
        for budget in requested:
            reference=condition['prior'][budget//65]
            base=score(np.load(folder/f'clip_{budget}.npy'),truth)
            assert all(base[key]==reference[key] for key in base), (split,domain,seed,budget)
            candidate=score(np.load(folder/f'{challenger}_{budget}.npy'),truth)
            rows.append(dict(split=split,domain=domain,seed=seed,budget=budget,clip=base,candidate=candidate))
        if phase=='weights':
            # At both endpoints the classifier and weights are shared.
            numerator=mean((r['candidate']['accuracy']-r['clip']['accuracy']) for r in rows[-3:]) * 3
            rows.append(dict(split=split,domain=domain,seed=seed,budget='auc_0_260',delta=numerator/4))
    tallies=[]
    for budget in (*requested, 'auc_0_260') if phase=='weights' else requested:
        for domain in (*DOMAINS,'All'):
            group=[r for r in rows if r['budget']==budget and (domain=='All' or r['domain']==domain)]
            if budget=='auc_0_260':
                deltas=[100*r['delta'] for r in group]
                base=candidate=None
            else:
                base=100*mean(r['clip']['accuracy'] for r in group)
                candidate=100*mean(r['candidate']['accuracy'] for r in group)
                deltas=[100*(r['candidate']['accuracy']-r['clip']['accuracy']) for r in group]
            tallies.append(dict(budget=budget,domain=domain,base_pct=base,candidate_pct=candidate,delta_pp=mean(deltas),
                                wins=sum(d>1e-10 for d in deltas),ties=sum(abs(d)<=1e-10 for d in deltas),
                                losses=sum(d< -1e-10 for d in deltas)))
    return dict(rows=rows,tallies=tallies)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['backbone','weights','audit'])
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--use-local',action='store_true')
    args=parser.parse_args()
    out=args.artifact_root/'study10';out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.run.lock',timeout=0),threadpool_limits(limits=4):
        paths,records,source,conditions,clip_path,protocol=load_context(args)
        protocol_path=out/'protocol.json'
        if protocol_path.exists():
            assert read(protocol_path)==protocol, 'Protocol mismatch. Use a separate artifact root.'
        else:
            assert args.phase!='audit'
            write_json(protocol_path,protocol)
        oracle=np.asarray([record['label'] for record in records])
        clip_features=np.load(clip_path).astype(np.float64)
        start=time.perf_counter()
        if args.phase=='backbone':
            siglip,_=encode_siglip(args.model_dir,records,source,paths,out,protocol)
            execute({'clip':BACKBONE_BUDGETS,'siglip':BACKBONE_BUDGETS},conditions,out,source,oracle,
                    dict(clip=clip_features,siglip=siglip.astype(np.float64)))
        elif args.phase=='weights':
            execute({'clip':WEIGHT_BUDGETS,'scheduled':WEIGHT_BUDGETS},conditions,out,source,oracle,
                    dict(clip=clip_features,scheduled=clip_features))
        else:
            siglip,_=encode_siglip(None,records,source,paths,out,protocol)
            seed=conditions[0]['seed']
            subset=[condition for condition in conditions if condition['seed']==seed]
            execute({'clip':(520,), 'siglip':(520,), 'scheduled':(65,)},subset,out,source,oracle,
                    dict(clip=clip_features,siglip=siglip.astype(np.float64),scheduled=clip_features),audit=True)
            for phase in ('backbone','weights'):
                assert summarize(conditions,oracle,out,phase)==read(out/f'{phase}.json')['results']
            write_json(out/'audit.json',dict(passed=True,refit_exact=len(subset)*3,
                                           recomputed_pairs=126,baseline_matches=90,seconds=time.perf_counter()-start))
            print(read(out/'audit.json'),flush=True)
            return
        results=summarize(conditions,oracle,out,args.phase)
        write_json(out/f'{args.phase}.json',dict(results=results,seconds=time.perf_counter()-start))
        for row in results['tallies']:
            print(row,flush=True)


if __name__=='__main__':
    main()
