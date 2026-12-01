"""Predeclared 7-method, 3-domain, 3-split, 5-seed frozen-CLIP study."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from filelock import FileLock
from run_clip_comparison import Trainer,sha,atomic_json,save_model,score
from adaptive_strategies import METHODS,RULE,softmax,calibrate,neighborhood,acquire


def logits(trainer,model,ids):
    with torch.inference_mode():
        return model(trainer.features[ids]).cpu().numpy()


def prepare(args):
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((args.base_cache/'manifest.json').read_text())
    prior=json.loads((args.prior/'clip_results/protocol.json').read_text())
    features=np.load(args.clip_cache/'clip_features.npy')
    labels=np.array([r['label'] for r in manifest['records']])
    source=np.array(prior['splits']['Product']['train']); val=np.array(prior['splits']['Product']['test'])
    assert sha(args.clip_cache/'clip_features.npy')==prior['feature_sha256']['clip_vit_b32']
    config=json.loads((args.prior/'clip_results/source/clip_vit_b32/selected_config.json').read_text())
    config={k:config[k] for k in ['lr','epochs','regularization']}
    trainer=Trainer(features,labels)
    scale=json.loads((args.clip_cache/'features_complete.json').read_text())['zero_shot_logit_scale']
    teacher_logits=features@np.load(args.clip_cache/'clip_text_features.npy').T*scale
    teacher_temperature,nll=calibrate(teacher_logits[val],labels[val])
    teacher_p=softmax(teacher_logits/teacher_temperature)
    margin=np.sort(teacher_p[val],axis=1)[:,-1]-np.sort(teacher_p[val],axis=1)[:,-2]
    correct=teacher_p[val].argmax(axis=1)==labels[val]
    margin_min=float(np.quantile(margin[correct],RULE['margin_source_quantile']))
    splits={'original':prior['splits']}
    for split_seed in [20261202,20261203]:
        mapping={'Product':prior['splits']['Product']}
        for domain in ['Real','Clipart','Art']:
            ids=np.sort(np.r_[prior['splits'][domain]['train'],prior['splits'][domain]['test']])
            pool,test=train_test_split(ids,test_size=.2,stratify=labels[ids],random_state=split_seed)
            mapping[domain]={'train':sorted(pool.tolist()),'test':sorted(test.tolist())}
        splits[str(split_seed)]=mapping
    for domain in ['Real','Clipart','Art']:
        assert len({tuple(mapping[domain]['test']) for mapping in splits.values()})==3, 'Repeated test split'
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'methods':METHODS,'rules':RULE,
        'domains':['Real','Clipart','Art'],'seeds':[11,22,33,44,55],'splits':splits,'classifier':config,
        'query_size':65,'rounds':8,'teacher_temperature':teacher_temperature,'teacher_source_nll':nll,
        'teacher_margin_min':margin_min,'source_train_ids':source.tolist(),'source_validation_ids':val.tolist(),
        'calibration':'Teacher once; current classifier each round; temperatures minimize NLL on Product validation only. Baseline entropy uses uncalibrated predictions.',
        'development':'No target validation labels, hyperparameter search or target accuracy during speed benchmark. Semantic thresholds fixed before formal evaluation. Two earlier partial executions archived without inspecting target scores: fixed ordinary shortlist at 325 across quotas; changed resplit seeds to avoid duplicating the historical Art split. All three test ID sets must differ within each domain.',
        'evaluation':'All images have previously participated in the project. Resplits test sensitivity, not independent external generalization. No results-based method changes after lock.',
        'labels':'Acquire accepts no true labels. Test IDs excluded from training pool and neighbor graph. Target truth revealed after selection.',
        'badge':'Original pseudo-label last-layer gradient k-means++ using exact factorized distances, including bias, raw classifier probabilities.',
        'code_sha256':{n:sha(Path(__file__).with_name(n)) for n in ['run_adaptive.py','adaptive_strategies.py','run_clip_comparison.py','strategies.py','prepare.py']},
        'feature_sha256':sha(args.clip_cache/'clip_features.npy'),'text_sha256':sha(args.clip_cache/'clip_text_features.npy'),
        'manifest_sha256':sha(args.base_cache/'manifest.json'),'environment':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)}}
    protocol_path=args.output/'protocol.json'
    if protocol_path.exists():
        old=json.loads(protocol_path.read_text()); protocol['created_utc']=old['created_utc']; assert protocol==old
    else:
        atomic_json(protocol_path,protocol)
    return trainer,features,labels,source,val,teacher_p,protocol


def execute(args):
    limits=threadpool_limits(limits=4)
    trainer,features,labels,source,val,teacher_p,protocol=prepare(args)
    config=protocol['classifier']; margin_min=protocol['teacher_margin_min']
    if args.benchmark:
        pool=np.array(protocol['splits']['original']['Real']['train'])
        start=time.perf_counter()
        support,dense,neighbors,density,cutoff=neighborhood(features,pool,teacher_p)
        graph_seconds=time.perf_counter()-start
        # Representative 65-label state; selected uniformly without using truth.
        labeled=np.sort(np.random.default_rng(777).choice(pool,65,replace=False)); pool=pool[~np.isin(pool,labeled)]
        model,_=trainer.fit(source,labeled,777,config)
        raw_p=trainer.predict(model,pool)
        temperature,_=calibrate(logits(trainer,model,val),labels[val])
        p=softmax(logits(trainer,model,pool)/temperature)
        timings=[]
        for method in METHODS:
            for repeat in range(3):
                t=time.perf_counter()
                selected,info=acquire(method,features,pool,labeled,raw_p,p,teacher_p,support,dense,margin_min,np.random.default_rng(777))
                query=time.perf_counter()-t
                _,training=trainer.fit(source,np.r_[labeled,selected],777,config)
                timings.append({'method':method,'repeat':repeat,'query_seconds':query,'training_seconds':training,**info})
        atomic_json(args.output/'benchmark.json',{'graph_seconds':graph_seconds,'timings':timings,
                    'peak_cuda_mib':torch.cuda.max_memory_allocated()/1024**2,'no_target_accuracy_evaluated':True})
        print(json.dumps({'graph_seconds':graph_seconds,'methods':{m:{'query_seconds':float(np.median([r['query_seconds'] for r in timings if r['method']==m])),
            'training_seconds':float(np.median([r['training_seconds'] for r in timings if r['method']==m])),
            'exploration_count':[r['exploration_count'] for r in timings if r['method']==m][0]} for m in METHODS}},indent=2),flush=True)
        return
    if (args.output/'execution_complete.json').exists():
        print('Already complete; retained execution timing',flush=True); return
    started=time.perf_counter(); completed=0
    initial={}
    for seed in protocol['seeds']:
        initial[seed],_=trainer.fit(source,[],seed,config)
        save_model(args.checkpoints/'source'/str(seed)/'head.pt',initial[seed])
    for split,mapping in protocol['splits'].items():
        for domain in protocol['domains']:
            base_pool=np.array(mapping[domain]['train']); test=np.array(mapping[domain]['test'])
            assert not set(base_pool).intersection(test)
            graph_start=time.perf_counter()
            support,dense,neighbors,density,cutoff=neighborhood(features,base_pool,teacher_p)
            graph_dir=args.output/'graphs'/split/domain; graph_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(graph_dir/'neighbors.npz',pool_ids=base_pool,neighbors=neighbors,density=density,support=support[base_pool],dense=dense[base_pool])
            atomic_json(graph_dir/'metadata.json',{'seconds':time.perf_counter()-graph_start,'density_cutoff':cutoff})
            for seed in protocol['seeds']:
                for method in METHODS:
                    directory=args.output/'runs'/split/domain/method/str(seed); directory.mkdir(parents=True,exist_ok=True)
                    metrics=directory/'metrics.json'; rows=json.loads(metrics.read_text()) if metrics.exists() else []
                    completed+=1
                    if len(rows)==9: continue
                    labeled=np.concatenate([np.array(r['selected_ids'],dtype=np.int64) for r in rows]) if rows else np.array([],dtype=np.int64)
                    pool=base_pool[~np.isin(base_pool,labeled)]
                    rng=np.random.default_rng(seed)
                    if rows: rng.bit_generator.state=rows[-1]['rng_state']
                    model=trainer.fit(source,labeled,seed,config)[0] if len(labeled) else initial[seed]
                    for round_index in range(len(rows),9):
                        selected=np.array([],dtype=np.int64); query_seconds=train_seconds=cal_seconds=0.; info={'exploration_count':0,'exploration_ids':[]}
                        temp=None; pre=np.array([],dtype=np.int64); teacher_pre=np.array([],dtype=np.int64)
                        if round_index:
                            t=time.perf_counter()
                            raw_p=trainer.predict(model,pool)
                            temp,nll=calibrate(logits(trainer,model,val),labels[val])
                            student_p=softmax(logits(trainer,model,pool)/temp)
                            cal_seconds=time.perf_counter()-t
                            t=time.perf_counter()
                            selected,info=acquire(method,features,pool,labeled,raw_p,student_p,teacher_p,support,dense,margin_min,rng)
                            query_seconds=time.perf_counter()-t
                            pre=raw_p[np.searchsorted(pool,selected)].argmax(axis=1)
                            teacher_pre=teacher_p[selected].argmax(axis=1)
                            labeled=np.r_[labeled,selected]; pool=pool[~np.isin(pool,selected)]
                            model,train_seconds=trainer.fit(source,labeled,seed,config)
                        p_test=trainer.predict(model,test)
                        assert len(labeled)==round_index*65 and len(set(labeled))==len(labeled)
                        np.savez_compressed(directory/f'round_{round_index:02d}.npz',test_ids=test,labeled_ids=labeled,probabilities=p_test)
                        if round_index==8:
                            save_model(args.checkpoints/'runs'/split/domain/method/str(seed)/'final.pt',model)
                        rows.append({'split':split,'domain':domain,'seed':seed,'method':method,'round':round_index,'budget':len(labeled),
                                     'selected_ids':selected.tolist(),'pre_predictions':pre.tolist(),'teacher_predictions':teacher_pre.tolist(),
                                     'selected_labels':labels[selected].tolist(),'temperature':temp,'query_seconds':query_seconds,
                                     'training_seconds':train_seconds,'calibration_prediction_seconds':cal_seconds,'rng_state':rng.bit_generator.state,
                                     **info,**score(p_test,labels[test])})
                        atomic_json(metrics,rows)
                    atomic_json(args.output/'progress.json',{'completed':completed,'total':315,'split':split,'domain':domain,'method':method,'seed':seed})
                    print(f'Complete {completed}/315: {split} {domain} {method} {seed}',flush=True)
    atomic_json(args.output/'execution_complete.json',{'wall_seconds':time.perf_counter()-started,'runs':315,'budget_points':2835,
                'peak_cuda_mib':torch.cuda.max_memory_allocated()/1024**2})
    print('All 315 adaptive study runs complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-cache',type=Path,default=Path('work/officehome_cache'))
    parser.add_argument('--clip-cache',type=Path,default=Path('work/officehome_clip'))
    parser.add_argument('--prior',type=Path,default=Path('outputs/OfficeHome_CLIP'))
    parser.add_argument('--output',type=Path,default=Path('outputs/OfficeHome_adaptive/adaptive_results'))
    parser.add_argument('--checkpoints',type=Path,default=Path('work/officehome_adaptive/checkpoints'))
    parser.add_argument('--benchmark',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    with FileLock(args.output/'.execution.lock',timeout=0): execute(args)
