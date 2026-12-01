"""Replay selected acquisition/pseudo-label batches from saved preceding checkpoints."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import study
from reliable import ROOT, reliability, query, pseudo_set
from adaptive_strategies import softmax, calibrate
from strategies import select_batch
from coupled_model import logits
from run_coupled import restore, refresh
from run_clip_comparison import atomic_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--use-local',action='store_true')
    parser.add_argument('--phase',choices=['pilot','full'],default='full')
    args = parser.parse_args()
    output = args.artifact_root.resolve()/'replays/06_reliable_active_learning'/args.phase
    protocol = study.read(output/'protocol.json')
    for name in ['study.py','reliable.py']:
        assert sha(Path(__file__).with_name(name))==protocol['code_sha256'][name]
    started = time.perf_counter()
    records = []
    shared_prefix_points = 0
    if args.phase=='full':
        pilot = args.artifact_root.resolve()/'replays/06_reliable_active_learning/pilot'
        for domain in study.DOMAINS:
            for arm in list(study.ARMS)[:4]:
                relative = Path('runs')/'original'/domain/arm/'11'/'metrics.json'
                before,after = study.read(pilot/relative),study.read(output/relative)
                for first,second in zip(before,after):
                    for key in ['accuracy','macro_recall','selected_ids','selected_labels','pseudo_count','pseudo_classes']:
                        assert first[key]==second[key],(domain,arm,first['round'],key,'pilot prefix mismatch')
                    shared_prefix_points += 1
        assert shared_prefix_points==60
    with threadpool_limits(limits=4):
        data = study.load(args)
        tail,tokens,frozen,teacher,oracle,source,val = (data[k] for k in ['tail','tokens','frozen','teacher','oracle','source','val'])
        for split,mapping in protocol['splits'].items():
            for domain in study.DOMAINS:
                base_pool,test = np.array(mapping[domain]['train']),np.array(mapping[domain]['test'])
                infer_ids = np.sort(np.r_[val,base_pool,test])
                for arm in ['B_supervised_reliable','C_ssl_combined','D_ssl_reliable']:
                    run = output/'runs'/split/domain/arm/'11'
                    rows = study.read(run/'metrics.json')
                    for index in [1,protocol['rounds']]:
                        before = np.load(run/f'round_{index-1:02d}.npz')
                        after = np.load(run/f'round_{index:02d}.npz')
                        labeled = before['labeled_ids']
                        pool = base_pool[~np.isin(base_pool,labeled)]
                        head = torch.nn.Linear(512,65).cuda()
                        restore(run/f'round_{index-1:02d}.pt',head,tail)
                        features = frozen if index==1 else refresh('lora',tail,tokens,frozen,infer_ids)
                        temperature,_ = calibrate(logits(head,features,val),oracle[val])
                        raw = softmax(logits(head,features,pool))
                        student = softmax(logits(head,features,pool)/temperature)
                        known = np.full(len(oracle),-1,dtype=np.int64)
                        known[source] = oracle[source]
                        known[labeled] = oracle[labeled]
                        rel = reliability(teacher,val,oracle[val],labeled,known[labeled])
                        if arm.startswith('C_'):
                            selected = select_batch('combined',features,pool,labeled,raw,65,np.random.default_rng(11))
                        else:
                            selected = query(features,pool,labeled,student,teacher,rel)
                        assert selected.tolist()==rows[index]['selected_ids']
                        selected_teacher_before_oracle = teacher[selected].copy()
                        known[selected] = oracle[selected]
                        labeled = np.r_[labeled,selected]
                        assert np.array_equal(selected_teacher_before_oracle,teacher[selected])
                        pseudo_checked = not arm.startswith('B_')
                        if pseudo_checked:
                            keep = ~np.isin(pool,selected)
                            rel = reliability(teacher,val,oracle[val],labeled,known[labeled])
                            expected = pseudo_set(pool[keep],student[keep],teacher,rel)
                            for field,saved_name in [('ids','pseudo_ids'),('targets','pseudo_targets'),('weights','pseudo_weights')]:
                                assert np.array_equal(expected[field],after[saved_name]),(split,domain,arm,index,field)
                            assert np.all(known[expected['ids']]==-1)
                        records.append(dict(split=split,domain=domain,arm=arm,seed=11,budget=index*65,
                                            acquisition_exact=True,pseudo_replayed=pseudo_checked))
    result = dict(passed=True,acquisition_batches=len(records),pseudo_batches=sum(x['pseudo_replayed'] for x in records),
                  pilot_prefix_exact_points=shared_prefix_points,
                  records=records,seconds=time.perf_counter()-started,auditor_sha256=sha(Path(__file__)),
                  scope='Representative first and last query rounds in B/C/D, seed 11, every domain/split. Reconstructed from preceding checkpoints and revealed labels; not a replay of every acquisition batch.')
    atomic_json(output/'selection_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)


if __name__=='__main__':
    main()
