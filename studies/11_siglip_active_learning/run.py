"""Compare four closed-loop SigLIP arms and matched low-budget weight controls."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import time
import warnings

from filelock import FileLock
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
STUDY09 = ROOT/'studies/09_backbone_active_learning'
STUDY10 = ROOT/'studies/10_siglip_domain_weights'
LEGACY_SPEC = importlib.util.spec_from_file_location('backbone_active_learning', STUDY09/'run.py')
legacy = importlib.util.module_from_spec(LEGACY_SPEC)
LEGACY_SPEC.loader.exec_module(legacy)
read,write,digest,score = legacy.read,legacy.save,legacy.digest,legacy.score
DOMAINS = legacy.DOMAINS
ARMS = ('combined','badge','reliable','reliable_scheduled')
EARLY = (65,130,195)
TOKENIZER_SHA = 'cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322'
TOKENIZER_CONFIG_BLOBS = {'tokenizer_config.json':'d97c5412159422c3b56fbc99076b1dcc25dd7856',
                          'special_tokens_map.json':'8d6368f7e735fbe4781bf6e956b7c6ad0586df80'}


def load(args):
    paths = legacy.inputs(ROOT,args.artifact_root,args.use_local)
    manifest_path=paths['base_cache']/'manifest.json'
    manifest=read(manifest_path)
    split_path=STUDY09/'results/protocol.json'
    split_protocol=read(split_path)
    assert split_protocol['manifest_sha256']==digest(manifest_path)
    encoder_path=STUDY10/'results/encoder.json'
    encoder=read(encoder_path)
    assert encoder['protocol']['comparison_manifest_sha256']==digest(manifest_path)
    feature_path=args.artifact_root/'study10/siglip_features.npy'
    assert digest(feature_path)==encoder['features_sha256']
    archived_code=[Path(__file__),Path(__file__).with_name('README.md')]
    archived_code += [ROOT/path for path in split_protocol['code_sha256']]
    for path, expected in split_protocol['code_sha256'].items():
        assert digest(ROOT/path)==expected
    protocol=dict(splits=split_protocol['splits'], seeds=split_protocol['seeds'],
                  rounds=8,query_size=65,arms=list(ARMS),
                  target_weights={str(b):b/520 for b in EARLY},
                  classifier=split_protocol['classifier'],
                  checkpoint=encoder['protocol']['model'],revision=encoder['protocol']['revision'],
                  weights_sha256=encoder['protocol']['weight_sha256'],
                  config_blob=encoder['protocol']['config_git_blobs']['config.json'],
                  tokenizer_sha256=TOKENIZER_SHA,tokenizer_config_blobs=TOKENIZER_CONFIG_BLOBS,
                  image_feature_sha256=encoder['features_sha256'],split_sha256=digest(split_path),
                  manifest_sha256=digest(manifest_path),
                  code_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in archived_code})
    features=np.load(feature_path).astype(np.float64)
    assert features.shape==(len(manifest['records']),768)
    return manifest,protocol,features


def text_logits(model_dir, manifest, protocol, features, out):
    path=out/'text_features.npy'
    marker=out/'text_encoder.json'
    if marker.exists():
        meta=read(marker)
        assert digest(path)==meta['features_sha256'] and meta['protocol_sha256']==digest(out/'protocol.json')
        return features @ np.load(path).T * meta['scale'] + meta['bias']
    assert model_dir is not None, '--model-dir is required for first text encoding'
    checkpoint=model_dir/'model.safetensors'
    assert digest(checkpoint)==protocol['weights_sha256']
    assert digest(model_dir/'tokenizer.json')==TOKENIZER_SHA
    expected_blobs = {**TOKENIZER_CONFIG_BLOBS,'config.json':protocol['config_blob']}
    for name,expected in expected_blobs.items():
        data=(model_dir/name).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==expected

    from safetensors import safe_open
    import torch
    import transformers
    from transformers import AutoTokenizer,SiglipTextConfig,SiglipTextModel

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=SiglipTextConfig.from_dict(read(model_dir/'config.json')['text_config'])
    tower=SiglipTextModel(cfg)
    with safe_open(checkpoint,framework='pt',device='cpu') as f:
        weights={key:f.get_tensor(key) for key in f.keys() if key.startswith('text_model.')}
        tower.load_state_dict(weights,strict=True)
        scale=float(f.get_tensor('logit_scale').exp().item())
        bias=float(f.get_tensor('logit_bias').item())
    del weights
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
    classes=[name.replace('_',' ').lower() for name in manifest['classes']]
    prompts=[f'This is a photo of {name}.' for name in classes]
    tokens=tokenizer(prompts,padding='max_length',max_length=64,truncation=True,return_tensors='pt')
    assert tokens.input_ids.shape==(65,64)
    tower.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        pooled=tower(**tokens.to('cuda')).pooler_output
        vectors=torch.nn.functional.normalize(pooled.float(),dim=1).cpu().numpy()
    assert vectors.shape==(65,768) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=2e-6)
    legacy.arr_save(path,vectors)
    write(marker,dict(features_sha256=digest(path),protocol_sha256=digest(out/'protocol.json'),
                      scale=scale,bias=bias,prompts=prompts,peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      transformers=transformers.__version__))
    print('SigLIP text teacher ready',flush=True)
    return features @ vectors.T * scale + bias


def classifier(features,source,labeled,oracle,scheduled):
    budget=len(labeled)
    if not scheduled or budget>=260 or budget==0:
        return legacy.fit(features,source,oracle[source],labeled,oracle[labeled])
    quota=budget/520
    ids=np.r_[source,labeled]
    weights=len(ids)*np.r_[np.full(len(source),(1-quota)/len(source)),np.full(budget,quota/budget)]
    model=LogisticRegression(C=10,solver='lbfgs',max_iter=2000,tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(features[ids],oracle[ids],sample_weight=weights)
    assert np.array_equal(model.classes_,np.arange(65))
    return model


def acquire(arm,features,model,teacher,source_val,oracle,available,queried,rng):
    if not len(queried):
        return np.sort(rng.choice(available,65,replace=False))
    logits=model.decision_function(features[available])
    raw=legacy.softmax(logits)
    if arm=='combined':
        return legacy.select_batch(arm,features,available,queried,raw,65,rng)
    if arm=='badge':
        return legacy.badge(features,available,raw,65,rng)
    t,_=legacy.calibrate(model.decision_function(features[source_val]),oracle[source_val])
    rel=legacy.reliability(teacher,source_val,oracle[source_val],queried,oracle[queried])
    return legacy.query(features,available,queried,legacy.softmax(logits/t),teacher,rel,65)


def rollout(arm,features,teacher,oracle,source,source_val,pool,test,seed,initial,shared):
    queried=np.empty(0,dtype=np.int64)
    selected=queried
    rng=np.random.default_rng(seed)
    model=initial
    batches,predictions,fixed=[],[],[]
    for step in range(9):
        budget=len(queried)
        batches.append(selected.tolist())
        predictions.append(model.predict(features[test]))
        if arm!='reliable_scheduled' and budget in EARLY:
            if budget==65:
                if 'scheduled' not in shared:
                    shared['scheduled']=classifier(features,source,queried,oracle,True)
                alternate=shared['scheduled']
            else:
                alternate=classifier(features,source,queried,oracle,True)
            fixed.append(alternate.predict(features[test]))
        if step==8:
            break
        available=np.setdiff1d(pool,queried)
        selected=acquire(arm,features,model,teacher,source_val,oracle,available,queried,rng)
        assert len(set(selected))==len(selected)==65 and set(selected).issubset(available)
        queried=np.r_[queried,selected]
        assert not np.intersect1d(queried,test).size
        scheduled=arm=='reliable_scheduled'
        key='scheduled' if scheduled else 'equal'
        if not step and key in shared:
            model=shared[key]
        else:
            model=classifier(features,source,queried,oracle,scheduled)
            if not step:
                shared[key]=model
    arrays=np.asarray(predictions+fixed,dtype=np.int16)
    return batches,arrays


def path_for(out,split,domain,seed,arm):
    return out/'runs'/split/domain/str(seed)/arm


def execute(out,protocol,features,oracle,source,source_val,teacher,audit):
    started=time.perf_counter()
    initial=classifier(features,source,np.empty(0,dtype=int),oracle,False)
    checked=0
    for split,domain,seed,pool,test in legacy.groups(protocol):
        shared={}
        for i,arm in enumerate(ARMS):
            folder=path_for(out,split,domain,seed,arm)
            if audit:
                if seed!=protocol['seeds'][0] or domain!=DOMAINS[i%3]:
                    continue
            elif (folder/'trajectory.json').exists():
                continue
            start=time.perf_counter()
            batches,arr=rollout(arm,features,teacher,oracle,source,source_val,pool,test,seed,initial,shared)
            if audit:
                assert read(folder/'trajectory.json')['batches']==batches
                assert np.array_equal(np.load(folder/'predictions.npy'),arr)
                checked+=1
            else:
                folder.mkdir(parents=True,exist_ok=True)
                legacy.arr_save(folder/'predictions.npy',arr)
                write(folder/'trajectory.json',dict(batches=batches,predictions_sha256=digest(folder/'predictions.npy')))
            print(split,domain,seed,arm,round(time.perf_counter()-start,1),'s',flush=True)
    return checked,time.perf_counter()-started


def measure(out,protocol,oracle):
    results=[]
    for split,domain,seed,pool,test in legacy.groups(protocol):
        truth=oracle[test]
        first=None
        for arm in ARMS:
            folder=path_for(out,split,domain,seed,arm)
            record=read(folder/'trajectory.json')
            path=folder/'predictions.npy'
            assert digest(path)==record['predictions_sha256']
            arr=np.load(path)
            assert arr.shape==(9 if arm=='reliable_scheduled' else 12,len(test))
            batches=record['batches']
            assert len(batches)==9 and batches[0]==[]
            assert all(len(batch)==65 for batch in batches[1:])
            selected=[i for batch in batches for i in batch]
            assert len(set(selected))==520 and set(selected).issubset(pool) and not set(selected).intersection(test)
            if first is None:
                first=batches[1]
            assert first==batches[1]
            rows=[dict(budget=65*i,selected_ids=ids,**score(pred,truth)) for i,(pred,ids) in enumerate(zip(arr,batches))]
            acc=[r['accuracy'] for r in rows]
            fixed=[dict(budget=b,**score(pred,truth)) for b,pred in zip(EARLY,arr[9:])]
            fixed_curve=[acc[0],*[point['accuracy'] for point in fixed],acc[4]] if fixed else []
            results.append(dict(split=split,domain=domain,seed=seed,arm=arm,rows=rows,fixed=fixed,
                                low_nauc=float(np.trapezoid(acc[:5])/4),nauc=float(np.trapezoid(acc)/8),
                                fixed_low_nauc=float(np.trapezoid(fixed_curve)/4) if fixed else None,
                                accuracy=acc[-1],macro_recall=rows[-1]['macro_recall']))
    assert len(results)==72 and sum(len(row['fixed']) for row in results)==162
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['run','audit'])
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--use-local',action='store_true')
    args=parser.parse_args()
    out=args.artifact_root/'study11';out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.run.lock',timeout=0),threadpool_limits(limits=4):
        manifest,protocol,features=load(args)
        protocol_path=out/'protocol.json'
        if protocol_path.exists():
            assert read(protocol_path)==protocol
        else:
            assert args.phase=='run'
            write(protocol_path,protocol)
        oracle=np.asarray([record['label'] for record in manifest['records']])
        product=protocol['splits']['original']['Product']
        source,source_val=np.asarray(product['train']),np.asarray(product['test'])
        logits=text_logits(args.model_dir,manifest,protocol,features,out)
        temperature,_=legacy.calibrate(logits[source_val],oracle[source_val])
        teacher=legacy.softmax(logits/temperature)
        audit=args.phase=='audit'
        checked,seconds=execute(out,protocol,features,oracle,source,source_val,teacher,audit)
        results=measure(out,protocol,oracle)
        if audit:
            assert checked==8 and read(out/'summary.json')['results']==results
            write(out/'audit.json',dict(passed=True,trajectory_replays=checked,points=648,fixed_points=162,seconds=seconds))
        else:
            write(out/'summary.json',dict(results=results,seconds=seconds,teacher_temperature=temperature))
        print(args.phase,'complete',seconds,flush=True)


if __name__=='__main__':
    main()
