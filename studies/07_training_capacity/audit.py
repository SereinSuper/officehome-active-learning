"""Recompute validation records and replay legacy baseline without test evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,clip
from threadpoolctl import threadpool_limits
from run import ROOT,read,save,sha,setup,Tail,source_head,legacy_fit

def main():
    p=argparse.ArgumentParser();p.add_argument('--use-local',action='store_true');p.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts');args=p.parse_args()
    setup();out=args.artifact_root/'study07'
    paths=dict(base_cache=args.artifact_root/'cache/base',clip_cache=args.artifact_root/'cache/clip',coupled_cache=args.artifact_root/'cache/coupled')
    if args.use_local:paths.update({k:Path(v) for k,v in read(ROOT/'local_paths.json')['inputs'].items()})
    protocol=read(out/'protocol.json');assert protocol['code_sha256']==sha(Path(__file__).with_name('run.py'))
    assert protocol['registration_sha256']==sha(Path(__file__).with_name('README.md'))
    manifest=read(paths['base_cache']/'manifest.json');points=0
    prior=read(paths.get('adaptive_prior',args.artifact_root/'replays/04_semantic_exploration')/'adaptive_results/protocol.json')['splits']['original']
    assert all(manifest['splits'][d]==prior[d] for d in manifest['splits'])
    manifest['splits']=prior
    for phase in ['pilot','confirm']:
        if not (out/f'{phase}_summary.json').exists():continue
        summary=read(out/f'{phase}_summary.json')
        for row in summary['rows']:
            d,e,*extra=row['candidate'].split('_');folder=out/phase/row['domain']/str(row['seed'])/str(row['budget'])/d
            data=np.load(folder/('memory.npz' if extra else e+'.npz'))
            assert data['training_ids'].tolist()==row['train_ids']
            assert data['validation_ids'].tolist()==row['validation_ids']
            assert len(row['train_ids'])+len(row['validation_ids'])==row['budget']
            assert not set(row['train_ids']).intersection(row['validation_ids'])
            assert not set(row['train_ids']+row['validation_ids']).intersection(manifest['splits'][row['domain']]['test'])
            assert np.array_equal(data['truth'],[manifest['records'][i]['label'] for i in row['validation_ids']])
            assert float((data['probabilities'].argmax(1)==data['truth']).mean())==row['accuracy'];points+=1
    model,_=clip.load(str((paths['clip_cache']/'ViT-B-32.pt').resolve()),device='cuda',jit=False)
    frozen=np.load(paths['coupled_cache']/'frozen_features.npy');tokens=np.load(paths['coupled_cache']/'prefix_tokens.npy',mmap_mode='r')
    source=np.array(manifest['splits']['Product']['train']);known=np.full(len(frozen),-1,dtype=np.int64)
    for i in source:known[i]=manifest['records'][i]['label']
    initial=source_head(frozen,known,source,11);replays=[]
    pilot=read(out/'pilot_summary.json')
    for domain in ['Real','Clipart','Art']:
        row=next(r for r in pilot['rows'] if r['domain']==domain and r['budget']==130 and r['candidate']=='d1_e3')
        labels=known.copy();train=np.array(row['train_ids'])
        for i in train:labels[i]=manifest['records'][i]['label']
        tail=Tail(model.visual,11).cuda();head,_,_=legacy_fit(tail,tokens,frozen,labels,source,train,11,initial,'lora')
        expected=torch.load(out/'pilot'/domain/'11'/'130'/'d1'/'e3.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(v.detach().cpu(),expected['head'][k]) for k,v in head.state_dict().items())
        assert all(torch.equal(v,expected['adapter'][k]) for k,v in tail.adapter_state().items())
        replays.append(dict(domain=domain,legacy_baseline_parameters_exact=True))
    result=dict(passed=True,validation_points_recomputed=points,legacy_replays=replays,test_evaluated=False,auditor_sha256=sha(Path(__file__)))
    save(out/'audit.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
