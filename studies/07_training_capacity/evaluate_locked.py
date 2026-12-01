"""Evaluate only the locked candidate and matched baseline after confirmation passes."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,clip
from threadpoolctl import threadpool_limits
from run import ROOT,read,save,sha,setup,Tail,MultiTail,encode

def main():
    p=argparse.ArgumentParser();p.add_argument('--use-local',action='store_true');p.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts');args=p.parse_args()
    setup();out=args.artifact_root/'study07';pilot=read(out/'pilot_summary.json');confirm=read(out/'confirm_summary.json')
    assert pilot['expand'] and confirm['expand'],'Validation gate failed; test evaluation prohibited'
    assert pilot['winner']==confirm['winner'];winner=pilot['winner']
    assert sha(Path(__file__).with_name('run.py'))==read(out/'protocol.json')['code_sha256']
    if (out/'test_summary.json').exists():print('Completed locked evaluation retained');return
    assert not winner.endswith('memory'),'Memory candidate needs a separately reviewed evaluator'
    paths=dict(base_cache=args.artifact_root/'cache/base',clip_cache=args.artifact_root/'cache/clip',coupled_cache=args.artifact_root/'cache/coupled',adaptive_prior=args.artifact_root/'replays/04_semantic_exploration')
    if args.use_local:paths.update({k:Path(v) for k,v in read(ROOT/'local_paths.json')['inputs'].items()})
    manifest=read(paths['base_cache']/'manifest.json');splits=read(paths['adaptive_prior']/'adaptive_results/protocol.json')['splits']['original']
    model,_=clip.load(str((paths['clip_cache']/'ViT-B-32.pt').resolve()),device='cuda',jit=False);model.eval().requires_grad_(False)
    rows=[]
    for phase,summary in [('pilot',pilot),('confirm',confirm)]:
      for row in summary['rows']:
        if row['candidate'] not in ['d1_e3',winner]:continue
        domain,seed,budget=row['domain'],row['seed'],row['budget'];d,e=row['candidate'].split('_');depth=int(d[1:])
        test=np.array(splits[domain]['test']);assert not set(test).intersection(row['train_ids']+row['validation_ids'])
        truth=np.array([manifest['records'][i]['label'] for i in test])
        tail=Tail(model.visual,seed).cuda() if depth==1 else MultiTail(model.visual,depth,seed).cuda()
        checkpoint=out/phase/domain/str(seed)/str(budget)/d/(e+'.pt');saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        with torch.no_grad():
          for name,param in tail.named_parameters():
            if name in saved['adapter']:param.copy_(saved['adapter'][name].to(param))
        head=torch.nn.Linear(512,65).cuda();head.load_state_dict(saved['head']);head.eval()
        tokens=np.load(paths['coupled_cache']/'prefix_tokens.npy' if depth==1 else out/f'depth{depth}.npy',mmap_mode='r')
        features=encode(tail,tokens,test)
        with torch.inference_mode():prob=torch.softmax(head(torch.as_tensor(features,device='cuda')),1).cpu().numpy()
        pred=prob.argmax(1)
        destination=out/'test_predictions'/domain/str(seed)/str(budget)/(row['candidate']+'.npz');destination.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(destination,probabilities=prob,test_ids=test,truth=truth)
        check=np.load(destination);assert np.array_equal(check['probabilities'],prob)
        rows.append(dict(domain=domain,seed=seed,budget=budget,candidate=row['candidate'],accuracy=float((pred==truth).mean()),macro_recall=float(np.mean([(pred[truth==c]==c).mean() for c in range(65)])),checkpoint_sha256=sha(checkpoint)))
        del tail,head;torch.cuda.empty_cache()
    pairs=[]
    for row in rows:
        if row['candidate']!=winner:continue
        base=next(r for r in rows if r['candidate']=='d1_e3' and all(r[k]==row[k] for k in ['domain','seed','budget']))
        pairs.append(dict(domain=row['domain'],seed=row['seed'],budget=row['budget'],delta_pp=(row['accuracy']-base['accuracy'])*100))
    result=dict(winner=winner,rows=rows,pairs=pairs,mean_delta_pp=float(np.mean([r['delta_pp'] for r in pairs])),evaluator_sha256=sha(Path(__file__)),scope='Locked candidate versus matched random-label baseline; 80% budget used for fitting, 20% for validation. Original historically observed test split; not an independent new dataset, not a comparison against stage06 BADGE.')
    save(out/'test_summary.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','pairs']}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
