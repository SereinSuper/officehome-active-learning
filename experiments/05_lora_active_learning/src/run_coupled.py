"""Frozen-vs-LoRA matched active learning, locked before inspecting target results."""
import argparse,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch,clip
from filelock import FileLock
from threadpoolctl import threadpool_limits
from coupled_model import setup,Tail,encode,fit,source_head,logits,CONFIG
from adaptive_strategies import acquire,softmax,calibrate,RULE
from run_clip_comparison import atomic_json,sha,score

METHODS=['random','combined','disagreement20'];DOMAINS=['Real','Clipart','Art'];SEEDS=[11,22,33]

def save_checkpoint(path,head,tail,mode):
    path.parent.mkdir(parents=True,exist_ok=True)
    state={'head':{n:v.detach().cpu() for n,v in head.state_dict().items()},
           'adapter':tail.adapter_state(),'mode':mode}
    tmp=path.with_suffix('.partial');torch.save(state,tmp);tmp.replace(path)

def restore(path,head,tail):
    state=torch.load(path,map_location='cpu',weights_only=True)
    head.load_state_dict(state['head']);tail.load_adapter(state['adapter'])

def refresh(mode,tail,tokens,frozen,ids):
    if mode=='frozen':return frozen
    features=np.zeros_like(frozen);features[ids]=encode(tail,tokens,ids)
    return features

def prepare(args):
    setup()
    prior=json.loads((args.prior/'adaptive_results/protocol.json').read_text())
    manifest=json.loads((args.base_cache/'manifest.json').read_text())
    cache=json.loads((args.cache/'cache_complete.json').read_text())
    assert cache['manifest_sha256']==sha(args.base_cache/'manifest.json')
    assert cache['config']==CONFIG
    assert cache['features_sha256']==sha(args.cache/'frozen_features.npy')
    assert cache['weights_sha256']==sha(args.weights)
    assert cache['code_sha256']['coupled_model.py']==sha(Path(__file__).with_name('coupled_model.py'))
    tokens=np.load(args.cache/'prefix_tokens.npy',mmap_mode='r')
    frozen=np.load(args.cache/'frozen_features.npy');labels=np.array([r['label'] for r in manifest['records']])
    oldfeatures=np.load(args.clip_cache/'clip_features.npy');text=np.load(args.clip_cache/'clip_text_features.npy')
    scale=json.loads((args.clip_cache/'features_complete.json').read_text())['zero_shot_logit_scale']
    teacher=softmax(oldfeatures@text.T*scale/prior['teacher_temperature'])
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'modes':['frozen','lora'],'methods':METHODS,
        'domains':DOMAINS,'seeds':SEEDS,'query_size':65,'rounds':8,'splits':prior['splits']['original'],
        'config':CONFIG,'semantic_rules':RULE,'teacher_temperature':prior['teacher_temperature'],'teacher_margin_min':prior['teacher_margin_min'],
        'trainable_lora_parameters':12288,'trainable_classifier_parameters':33345,
        'loss':'Equal source and queried-target cross entropy; 32 source + 32 target per batch; target sampled with replacement.',
        'training':'At every nonzero budget reset encoder adapter and head to common source-only initial state. Three fixed source epochs (121 steps each). All queried target labels available. No target-validation tuning or test-based early stopping.',
        'acquisition':'Current encoder features, current classifier raw probabilities for ordinary entropy, source-calibrated probabilities for disagreement; original frozen CLIP teacher retained. Fixed 13 maximum semantic exploration queries.',
        'refresh':'Frozen first 11 visual blocks cached. Last visual block Q/V low-rank updates trained and recomputed after each query. Test features evaluated but never included in acquisition candidates or anchors.',
        'comparison':'Random selected IDs must match across encoders. Combination and disagreement trajectories may select different images. Nine additional final-budget LoRA fits replay frozen combined query sets to isolate training with identical labels.',
        'evaluation':'Historical original split, three paired seeds. Prior test outcomes influenced choosing the fixed disagreement method. This is a prespecified follow-up, not independent confirmation on unseen data; no methods or hyperparameters changed after this protocol lock.',
        'primary_metrics':['accuracy_at_520','normalized_budget_accuracy_auc_0_520'],
        'questions':['Does Q/V LoRA improve matched frozen random training?','Does disagreement20 beat combined within LoRA?','Does LoRA improve on the exact frozen combined selected set?'],
        'interpretation':'Three seed differences are descriptive. Report every domain and seed; no significance or cross-split robustness claim. Retain all negative outcomes.',
        'feature_cache':cache,'teacher_feature_sha256':sha(args.clip_cache/'clip_features.npy'),'text_sha256':sha(args.clip_cache/'clip_text_features.npy'),
        'code_sha256':{n:sha(Path(__file__).with_name(n)) for n in ['run_coupled.py','coupled_model.py','adaptive_strategies.py','strategies.py','run_clip_comparison.py','prepare.py']},
        'environment':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)}}
    path=args.output/'protocol.json'
    if path.exists():
        old=json.loads(path.read_text());protocol['created_utc']=old['created_utc'];assert protocol==old
    else:atomic_json(path,protocol)
    return tokens,frozen,labels,teacher,protocol

def main(args):
    limits=threadpool_limits(limits=4)
    tokens,frozen,labels,teacher,protocol=prepare(args)
    if args.lock_only:
        print('Protocol locked; no target scores inspected',flush=True);return
    if (args.output/'execution_complete.json').exists():
        print('Existing completed execution retained',flush=True);return
    start=time.perf_counter();model,_=clip.load(str(args.weights.resolve()),device='cuda',jit=False)
    model.eval().requires_grad_(False);tail=Tail(model.visual).cuda();del model;torch.cuda.empty_cache()
    source=np.array(protocol['splits']['Product']['train']);val=np.array(protocol['splits']['Product']['test'])
    support=np.zeros(len(frozen));dense=np.ones(len(frozen),dtype=bool)
    source_heads={};adapter_initial={}
    for seed in SEEDS:
        source_heads[seed]=source_head(frozen,labels,source,seed)
        torch.manual_seed(seed)
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(tail.q_A,a=5**.5);tail.q_B.zero_()
            torch.nn.init.kaiming_uniform_(tail.v_A,a=5**.5);tail.v_B.zero_()
        adapter_initial[seed]=tail.adapter_state()
        p=args.checkpoints/'source'/str(seed)/'head.pt';p.parent.mkdir(parents=True,exist_ok=True);torch.save(source_heads[seed],p)
    frozen_reference={n:p.detach().cpu().clone() for n,p in tail.named_parameters() if n not in adapter_initial[SEEDS[0]]}
    completed=0;total=54;anchors=0
    for domain in DOMAINS:
        base_pool=np.array(protocol['splits'][domain]['train']);test=np.array(protocol['splits'][domain]['test'])
        infer_ids=np.sort(np.r_[val,base_pool,test])
        assert len(set(infer_ids))==len(infer_ids) and not set(base_pool).intersection(test)
        for seed in SEEDS:
            for mode in ['frozen','lora']:
                for method in METHODS:
                    directory=args.output/'runs'/domain/mode/method/str(seed);directory.mkdir(parents=True,exist_ok=True)
                    cp=args.checkpoints/'runs'/domain/mode/method/str(seed)
                    metric=directory/'metrics.json';rows=json.loads(metric.read_text()) if metric.exists() else []
                    completed+=1
                    if len(rows)==9:continue
                    tail.load_adapter(adapter_initial[seed]);head=torch.nn.Linear(512,65).cuda();head.load_state_dict(source_heads[seed])
                    labeled=np.concatenate([np.array(r['selected_ids'],dtype=np.int64) for r in rows]) if rows else np.array([],dtype=np.int64)
                    pool=base_pool[~np.isin(base_pool,labeled)];rng=np.random.default_rng(seed)
                    if rows:
                        restore(cp/f'round_{len(rows)-1:02d}.pt',head,tail);rng.bit_generator.state=rows[-1]['rng_state']
                    features=refresh(mode,tail,tokens,frozen,infer_ids) if len(rows)>1 else frozen
                    for round_index in range(len(rows),9):
                        selected=np.array([],dtype=np.int64);train_seconds=query_seconds=refresh_seconds=0.;epochs=[]
                        info={'exploration_count':0,'exploration_ids':[]};temp=None
                        if round_index:
                            qstart=time.perf_counter();raw=softmax(logits(head,features,pool))
                            temp,nll=calibrate(logits(head,features,val),labels[val])
                            selected,info=acquire(method,features,pool,labeled,raw,softmax(logits(head,features,pool)/temp),
                                teacher,support,dense,protocol['teacher_margin_min'],rng)
                            query_seconds=time.perf_counter()-qstart
                            labeled=np.r_[labeled,selected];pool=pool[~np.isin(pool,selected)]
                            tail.load_adapter(adapter_initial[seed])
                            head,epochs,train_seconds=fit(tail,tokens,frozen,labels,source,labeled,seed,source_heads[seed],mode)
                            t=time.perf_counter();features=refresh(mode,tail,tokens,frozen,infer_ids);refresh_seconds=time.perf_counter()-t
                        ptest=softmax(logits(head,features,test))
                        assert len(labeled)==65*round_index and len(set(labeled))==len(labeled)
                        assert np.isfinite(ptest).all() and np.isfinite([e['loss'] for e in epochs]).all()
                        save_checkpoint(cp/f'round_{round_index:02d}.pt',head,tail,mode)
                        np.savez_compressed(directory/f'round_{round_index:02d}.npz',test_ids=test,labeled_ids=labeled,probabilities=ptest)
                        change=float(np.mean(np.linalg.norm(features[base_pool]-frozen[base_pool],axis=1)))
                        rows.append({'domain':domain,'mode':mode,'method':method,'seed':seed,'round':round_index,'budget':len(labeled),
                            'selected_ids':selected.tolist(),'selected_labels':labels[selected].tolist(),'rng_state':rng.bit_generator.state,
                            'temperature':temp,'training_seconds':train_seconds,'query_seconds':query_seconds,'refresh_seconds':refresh_seconds,
                            'epochs':epochs,'feature_change_mean_l2':change,**tail.delta_norms(),**info,**score(ptest,labels[test])})
                        atomic_json(metric,rows)
                        atomic_json(args.output/'progress.json',{'completed_runs':completed-1,'total_runs':total,'domain':domain,'seed':seed,'mode':mode,'method':method,'round':round_index,'elapsed_seconds':time.perf_counter()-start})
                    for n,p in tail.named_parameters():
                        if n in frozen_reference:assert torch.equal(p.detach().cpu(),frozen_reference[n]),n
                    if mode=='lora' and method=='random':
                        counterpart=json.loads((args.output/'runs'/domain/'frozen'/method/str(seed)/'metrics.json').read_text())
                        assert all(a['selected_ids']==b['selected_ids'] for a,b in zip(rows,counterpart))
                    print(f'Completed {completed}/{total}: {domain} seed {seed} {mode} {method}',flush=True)
            # Matched-label anchor: LoRA on frozen combination's exact 520 selected labels.
            anchor_dir=args.output/'anchors'/domain/str(seed);anchor_dir.mkdir(parents=True,exist_ok=True)
            if not (anchor_dir/'metrics.json').exists():
                saved=np.load(args.output/'runs'/domain/'frozen'/'combined'/str(seed)/'round_08.npz');labeled=saved['labeled_ids']
                tail.load_adapter(adapter_initial[seed]);head,epochs,seconds=fit(tail,tokens,frozen,labels,source,labeled,seed,source_heads[seed],'lora')
                features=refresh('lora',tail,tokens,frozen,infer_ids);p=softmax(logits(head,features,test))
                np.savez_compressed(anchor_dir/'final.npz',labeled_ids=labeled,test_ids=test,probabilities=p)
                save_checkpoint(args.checkpoints/'anchors'/domain/str(seed)/'final.pt',head,tail,'lora')
                atomic_json(anchor_dir/'metrics.json',{'domain':domain,'seed':seed,'training_seconds':seconds,'epochs':epochs,
                    'feature_change_mean_l2':float(np.mean(np.linalg.norm(features[base_pool]-frozen[base_pool],axis=1))),**tail.delta_norms(),**score(p,labels[test])})
            anchors+=1
    atomic_json(args.output/'execution_complete.json',{'wall_seconds':time.perf_counter()-start,'runs':54,'budget_points':486,
        'matched_label_anchors':anchors,'peak_cuda_mib':torch.cuda.max_memory_allocated()/1024**2,'frozen_base_parameters_unchanged':True})
    print('All 54 trajectories and 9 matched-label anchors complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=Path('work/officehome_coupled/cache'))
    p.add_argument('--base-cache',type=Path,default=Path('work/officehome_cache'));p.add_argument('--clip-cache',type=Path,default=Path('work/officehome_clip'))
    p.add_argument('--weights',type=Path,default=Path('work/officehome_clip/ViT-B-32.pt'));p.add_argument('--prior',type=Path,default=Path('outputs/OfficeHome_adaptive'))
    p.add_argument('--output',type=Path,default=Path('outputs/OfficeHome_coupled/coupled_results'))
    p.add_argument('--checkpoints',type=Path,default=Path('work/officehome_coupled/checkpoints'));p.add_argument('--lock-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with FileLock(a.output/'.execution.lock',timeout=0):main(a)
