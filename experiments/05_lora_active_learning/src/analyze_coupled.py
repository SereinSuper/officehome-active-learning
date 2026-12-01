"""Independent metrics, checkpoint reloads, acquisition replay and matched-set analysis."""
import argparse,json,csv,time
from pathlib import Path
import numpy as np
import torch,clip
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from coupled_model import setup,Tail,encode,fit,logits
from run_coupled import refresh,restore
from adaptive_strategies import acquire,softmax,calibrate
from run_clip_comparison import sha,atomic_json

def paired(a,b):
    x=(np.asarray(a)-np.asarray(b))*100
    return {'mean_pp':float(x.mean()),'by_seed_pp':x.tolist(),'wins':int((x>1e-10).sum()),
            'ties':int((abs(x)<=1e-10).sum()),'losses':int((x < -1e-10).sum())}

def main(args):
    started=time.perf_counter();setup();limits=threadpool_limits(limits=4)
    root=args.results;p=json.loads((root/'protocol.json').read_text());execution=json.loads((root/'execution_complete.json').read_text())
    for name,h in p['code_sha256'].items():assert sha(Path(__file__).with_name(name))==h,name
    assert sha(args.cache/'prefix_tokens.npy')==p['feature_cache']['prefix_sha256']
    assert sha(args.cache/'frozen_features.npy')==p['feature_cache']['features_sha256']
    manifest=json.loads((args.base_cache/'manifest.json').read_text());labels=np.array([r['label'] for r in manifest['records']])
    assert sha(args.base_cache/'manifest.json')==p['feature_cache']['manifest_sha256']
    records={};csv_rows=[];points=0
    for d in p['domains']:
        allowed=set(p['splits'][d]['train']);test=p['splits'][d]['test'];assert not allowed.intersection(test)
        for mode in p['modes']:
            for method in p['methods']:
                for seed in p['seeds']:
                    directory=root/'runs'/d/mode/method/str(seed);rows=json.loads((directory/'metrics.json').read_text());assert len(rows)==9
                    labeled=[]
                    for r,row in enumerate(rows):
                        assert row['round']==r and row['budget']==65*r
                        chosen=row['selected_ids'];assert len(chosen)==(65 if r else 0)
                        assert set(chosen).issubset(allowed) and not set(chosen).intersection(labeled)
                        labeled.extend(chosen);assert len(set(labeled))==65*r
                        saved=np.load(directory/f'round_{r:02d}.npz');probs=saved['probabilities']
                        assert saved['labeled_ids'].tolist()==labeled and saved['test_ids'].tolist()==test
                        assert probs.shape==(len(test),65) and np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
                        pred=probs.argmax(1);truth=labels[test]
                        acc=float((pred==truth).mean());recall=float(np.mean([(pred[truth==c]==c).mean() for c in range(65)]))
                        assert acc==row['accuracy'] and recall==row['macro_recall']
                        assert row['selected_labels']==labels[chosen].tolist()
                        assert set(row['exploration_ids']).issubset(chosen) and len(row['exploration_ids'])==row['exploration_count']<=13
                        if r:
                            assert len(row['epochs'])==3 and [x['steps'] for x in row['epochs']]==[121]*3
                            assert all(np.isfinite(e['loss']) for e in row['epochs'])
                            if mode=='lora':assert row['q_delta_norm']>0 and row['v_delta_norm']>0 and row['feature_change_mean_l2']>0
                            else:assert row['q_delta_norm']==row['v_delta_norm']==row['feature_change_mean_l2']==0
                        points+=1;csv_rows.append({k:row[k] for k in ['domain','mode','method','seed','budget','accuracy','macro_recall','feature_change_mean_l2','training_seconds','query_seconds','refresh_seconds']})
                    records[(d,mode,method,seed)]=rows
        for seed in p['seeds']:
            a=records[(d,'frozen','random',seed)];b=records[(d,'lora','random',seed)]
            assert [r['selected_ids'] for r in a]==[r['selected_ids'] for r in b]
            baseline=np.load(root/'runs'/d/'frozen'/'random'/str(seed)/'round_00.npz')['probabilities']
            for mode in p['modes']:
                for method in p['methods']:
                    assert np.array_equal(baseline,np.load(root/'runs'/d/mode/method/str(seed)/'round_00.npz')['probabilities'])
    assert len(records)==54 and points==486
    tokens=np.load(args.cache/'prefix_tokens.npy',mmap_mode='r');frozen=np.load(args.cache/'frozen_features.npy')
    model,_=clip.load(str(args.weights.resolve()),device='cuda',jit=False);model.eval().requires_grad_(False)
    tail=Tail(model.visual).cuda();del model;torch.cuda.empty_cache();head=torch.nn.Linear(512,65).cuda()
    val=np.array(p['splits']['Product']['test']);source=np.array(p['splits']['Product']['train'])
    old=np.load(args.clip_cache/'clip_features.npy');text=np.load(args.clip_cache/'clip_text_features.npy')
    scale=json.loads((args.clip_cache/'features_complete.json').read_text())['zero_shot_logit_scale']
    teacher=softmax(old@text.T*scale/p['teacher_temperature']);reloads=0;anchors={};selection_replays=0
    support=np.zeros(len(frozen));dense=np.ones(len(frozen),dtype=bool)
    for d in p['domains']:
        test=np.array(p['splits'][d]['test']);pool=np.array(p['splits'][d]['train']);ids=np.sort(np.r_[val,pool,test])
        anchors[d]=[]
        for mode in p['modes']:
            for method in p['methods']:
                for seed in p['seeds']:
                    cp=args.checkpoints/'runs'/d/mode/method/str(seed)
                    restore(cp/'round_08.pt',head,tail);features=refresh(mode,tail,tokens,frozen,ids)
                    actual=softmax(logits(head,features,test));saved=np.load(root/'runs'/d/mode/method/str(seed)/'round_08.npz')
                    assert np.array_equal(actual,saved['probabilities']),(d,mode,method,seed)
                    drift=float(np.mean(np.linalg.norm(features[pool]-frozen[pool],axis=1)))
                    assert drift==records[(d,mode,method,seed)][-1]['feature_change_mean_l2']
                    reloads+=1
                    # All frozen acquisition trajectories; both nonrandom LoRA methods for seed 11.
                    if mode=='frozen' or (seed==11 and method!='random'):
                        labeled=np.array([],dtype=np.int64);current_pool=pool.copy();rng=np.random.default_rng(seed)
                        for r in range(1,9):
                            restore(cp/f'round_{r-1:02d}.pt',head,tail)
                            features=frozen if r==1 else refresh(mode,tail,tokens,frozen,ids)
                            raw=softmax(logits(head,features,current_pool));temp,_=calibrate(logits(head,features,val),labels[val])
                            selected,info=acquire(method,features,current_pool,labeled,raw,softmax(logits(head,features,current_pool)/temp),teacher,support,dense,p['teacher_margin_min'],rng)
                            row=records[(d,mode,method,seed)][r]
                            assert selected.tolist()==row['selected_ids'] and info['exploration_ids']==row['exploration_ids']
                            labeled=np.r_[labeled,selected];current_pool=current_pool[~np.isin(current_pool,selected)];selection_replays+=1
        for seed in p['seeds']:
            directory=root/'anchors'/d/str(seed);saved=np.load(directory/'final.npz');row=json.loads((directory/'metrics.json').read_text())
            matched=np.load(root/'runs'/d/'frozen'/'combined'/str(seed)/'round_08.npz')
            assert np.array_equal(saved['labeled_ids'],matched['labeled_ids']) and np.array_equal(saved['test_ids'],test)
            restore(args.checkpoints/'anchors'/d/str(seed)/'final.pt',head,tail);features=refresh('lora',tail,tokens,frozen,ids)
            actual=softmax(logits(head,features,test));assert np.array_equal(actual,saved['probabilities'])
            pred=actual.argmax(1);truth=labels[test];assert float((pred==truth).mean())==row['accuracy']
            assert float(np.mean([(pred[truth==c]==c).mean() for c in range(65)]))==row['macro_recall']
            reloads+=1;anchors[d].append(row)
        print(f'Independent metric and checkpoint checks passed: {d}',flush=True)
    # Three independent fresh fits at different budgets, including parameter equality.
    training_replays=[]
    for d,r in [('Real',1),('Clipart',4),('Art',8)]:
        seed=11;cp=args.checkpoints/'runs'/d/'lora'/'disagreement20'/str(seed)
        state=torch.load(cp/'round_00.pt',map_location='cpu',weights_only=True);tail.load_adapter(state['adapter'])
        saved=np.load(root/'runs'/d/'lora'/'disagreement20'/str(seed)/f'round_{r:02d}.npz')
        h,epochs,seconds=fit(tail,tokens,frozen,labels,source,saved['labeled_ids'],seed,state['head'],'lora')
        reference=torch.load(cp/f'round_{r:02d}.pt',map_location='cpu',weights_only=True)
        for name,tensor in h.state_dict().items():assert torch.equal(tensor.cpu(),reference['head'][name])
        for name,tensor in tail.adapter_state().items():assert torch.equal(tensor,reference['adapter'][name])
        training_replays.append({'domain':d,'budget':r*65,'head_and_adapter_exact':True,'seconds':seconds})
    stats={};diff={};budgets=np.arange(9)*65
    for d in p['domains']:
        stats[d]={};diff[d]={}
        for mode in p['modes']:
            stats[d][mode]={}
            for method in p['methods']:
                runs=[records[(d,mode,method,s)] for s in p['seeds']]
                accuracy=np.array([[r['accuracy'] for r in rows] for rows in runs]);recall=np.array([[r['macro_recall'] for r in rows] for rows in runs])
                auc=np.trapezoid(accuracy,budgets,axis=1)/520
                stats[d][mode][method]={'accuracy_mean':accuracy.mean(0).tolist(),'accuracy_std':accuracy.std(0,ddof=1).tolist(),
                    'macro_recall_mean':recall.mean(0).tolist(),'final_by_seed':accuracy[:,-1].tolist(),'auc_by_seed':auc.tolist(),'auc_mean':float(auc.mean()),
                    'feature_change_mean':float(np.mean([rows[-1]['feature_change_mean_l2'] for rows in runs])),
                    'training_seconds_total':float(sum(r['training_seconds'] for rows in runs for r in rows)),
                    'refresh_seconds_total':float(sum(r['refresh_seconds'] for rows in runs for r in rows)),
                    'exploration_mean':float(np.mean([r['exploration_count'] for rows in runs for r in rows[1:]]))}
        for mode in p['modes']:
            a=stats[d][mode]['disagreement20'];b=stats[d][mode]['combined']
            diff[d][mode+'_disagreement_vs_combined']={k:paired(a[f'{k}_by_seed'],b[f'{k}_by_seed']) for k in ['final','auc']}
        for method in p['methods']:
            a=stats[d]['lora'][method];b=stats[d]['frozen'][method]
            diff[d]['lora_vs_frozen_'+method]={k:paired(a[f'{k}_by_seed'],b[f'{k}_by_seed']) for k in ['final','auc']}
        diff[d]['matched_frozen_combined_labels']=paired([x['accuracy'] for x in anchors[d]],stats[d]['frozen']['combined']['final_by_seed'])
    figures=root/'figures';figures.mkdir(exist_ok=True)
    colors={'random':'#87919B','combined':'#805AA3','disagreement20':'#3279B7'}
    names={'random':'Random','combined':'Combined','disagreement20':'Disagreement 20%'}
    for d in p['domains']:
        fig,ax=plt.subplots(figsize=(8.7,4.4))
        for mode in p['modes']:
            for method in p['methods']:
                v=stats[d][mode][method];mean=np.array(v['accuracy_mean'])*100;sd=np.array(v['accuracy_std'])*100
                ax.plot(budgets,mean,label=f'{mode.capitalize()} / {names[method]}',color=colors[method],ls='-' if mode=='lora' else '--',marker='o',ms=2.7)
                if mode=='lora':ax.fill_between(budgets,mean-sd,mean+sd,color=colors[method],alpha=.07)
        ax.set(xlabel='Newly labeled target images',ylabel='Test accuracy (%)',title=f'{d}: matched frozen vs last-block Q/V LoRA, 3 seeds')
        ax.grid(alpha=.16);ax.legend(fontsize=7.5,ncol=2);fig.tight_layout();fig.savefig(figures/f'curve_{d}.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8));x=np.arange(3)
    for i,method in enumerate(p['methods']):
        axs[0].bar(x+(i-1)*.24,[diff[d]['lora_vs_frozen_'+method]['final']['mean_pp'] for d in p['domains']],width=.23,label=names[method],color=colors[method])
    axs[1].bar(x-.17,[diff[d]['frozen_disagreement_vs_combined']['final']['mean_pp'] for d in p['domains']],width=.32,label='Frozen',color='#87919B')
    axs[1].bar(x+.17,[diff[d]['lora_disagreement_vs_combined']['final']['mean_pp'] for d in p['domains']],width=.32,label='LoRA',color='#3279B7')
    for ax,title in zip(axs,['LoRA minus matched frozen at 520','Disagreement minus combined at 520']):
        ax.set_xticks(x,p['domains']);ax.set_title(title,fontsize=10);ax.set_ylabel('Difference (percentage points)');ax.axhline(0,color='black',lw=.7);ax.legend(fontsize=7.5);ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(figures/'effects.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.7,3.7))
    for mode in p['modes']:
        for d in p['domains']:
            rows=[records[(d,mode,'disagreement20',s)][-1]['epochs'] for s in p['seeds']]
            ax.plot([1,2,3],np.mean([[e['target_loss'] for e in r] for r in rows],axis=0),marker='o',ls='-' if mode=='lora' else '--',label=f'{d} / {mode}')
    ax.set(xlabel='Epoch at budget 520',ylabel='Queried-target training CE',title='Training diagnostics on selected labels; not validation curves',xticks=[1,2,3]);ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(figures/'losses.png',dpi=180);plt.close(fig)
    verification={'runs':54,'budget_points':486,'matched_label_anchors':9,'checkpoint_reloads':reloads,'selection_batches_replayed':selection_replays,
        'fresh_training_replays':training_replays,'random_queries_match_across_modes':True,'source_and_test_isolation':True,
        'cache_and_code_hashes_match':True,'seconds':time.perf_counter()-started}
    summary={'main':stats,'differences':diff,'anchors':anchors,'execution':execution,'verification':verification,
        'benchmark':json.loads((args.cache/'benchmark.json').read_text())}
    atomic_json(root/'summary.json',summary)
    with (root/'budget_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(csv_rows[0]));w.writeheader();w.writerows(csv_rows)
    print(json.dumps({'verification':verification,'differences':diff},ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('outputs/OfficeHome_coupled/coupled_results'))
    p.add_argument('--cache',type=Path,default=Path('work/officehome_coupled/cache'));p.add_argument('--base-cache',type=Path,default=Path('work/officehome_cache'))
    p.add_argument('--clip-cache',type=Path,default=Path('work/officehome_clip'));p.add_argument('--weights',type=Path,default=Path('work/officehome_clip/ViT-B-32.pt'))
    p.add_argument('--checkpoints',type=Path,default=Path('work/officehome_coupled/checkpoints'));main(p.parse_args())
