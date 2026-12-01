"""Independent saved-prediction verification and descriptive split-aware analysis."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from threadpoolctl import threadpool_limits
from run_clip_comparison import Trainer,sha,atomic_json
from adaptive_strategies import acquire,softmax,calibrate

NAMES={'random':'Random','combined':'Combined','explore20':'Coverage 20%',
       'disagreement20':'Disagreement 20%','supported20':'Supported 20%','adaptive':'Adaptive','badge':'BADGE'}
COLORS={'random':'#87919B','combined':'#805AA3','explore20':'#BA8E2C','disagreement20':'#3279B7',
        'supported20':'#278779','adaptive':'#D65342','badge':'#33495D'}

def logits(trainer,model,ids):
    with torch.inference_mode():return model(trainer.features[ids]).cpu().numpy()

def paired(a,b):
    diff=np.asarray(a)-np.asarray(b)
    return {'mean_pp':float(diff.mean()*100),'min_pp':float(diff.min()*100),'max_pp':float(diff.max()*100),
            'wins':int((diff>1e-12).sum()),'ties':int((abs(diff)<=1e-12).sum()),'losses':int((diff < -1e-12).sum()),
            'by_run_pp':(diff*100).tolist()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path('outputs/OfficeHome_adaptive/adaptive_results'))
    parser.add_argument('--base-cache',type=Path,default=Path('work/officehome_cache'))
    parser.add_argument('--clip-cache',type=Path,default=Path('work/officehome_clip'))
    parser.add_argument('--prior',type=Path,default=Path('outputs/OfficeHome_CLIP'))
    parser.add_argument('--checkpoints',type=Path,default=Path('work/officehome_adaptive/checkpoints'))
    args=parser.parse_args(); root=args.results
    protocol=json.loads((root/'protocol.json').read_text())
    assert (root/'execution_complete.json').exists()
    for name,expected in protocol['code_sha256'].items():assert sha(Path(__file__).with_name(name))==expected
    assert sha(args.clip_cache/'clip_features.npy')==protocol['feature_sha256']
    assert sha(args.clip_cache/'clip_text_features.npy')==protocol['text_sha256']
    assert sha(args.base_cache/'manifest.json')==protocol['manifest_sha256']
    manifest=json.loads((args.base_cache/'manifest.json').read_text())
    truth=np.array([r['label'] for r in manifest['records']]); features=np.load(args.clip_cache/'clip_features.npy')
    records={}; points=0; old_matches=0
    csv_rows=[]
    for path in sorted((root/'runs').glob('*/*/*/*/metrics.json')):
        rows=json.loads(path.read_text()); assert len(rows)==9
        first=rows[0]; key=tuple(first[k] for k in ['split','domain','method','seed'])
        split,domain,method,seed=key
        allowed=set(protocol['splits'][split][domain]['train']); test=protocol['splits'][split][domain]['test']; labeled=[]
        assert not allowed.intersection(test)
        for r,row in enumerate(rows):
            chosen=row['selected_ids']; assert len(chosen)==(65 if r else 0)
            assert not set(chosen).intersection(labeled) and set(chosen).issubset(allowed)
            labeled.extend(chosen); assert len(set(labeled))==r*65
            assert row['budget']==r*65 and row['round']==r
            saved=np.load(path.parent/f'round_{r:02d}.npz')
            assert saved['test_ids'].tolist()==test and saved['labeled_ids'].tolist()==labeled
            p=saved['probabilities']; assert p.shape==(len(test),65) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-5)
            pred=p.argmax(axis=1); y=truth[test]
            acc=float((pred==y).mean()); recall=float(np.mean([(pred[y==c]==c).mean() for c in range(65)]))
            assert acc==row['accuracy'] and recall==row['macro_recall']
            assert row['selected_labels']==truth[chosen].tolist()
            assert set(row['exploration_ids']).issubset(chosen) and len(row['exploration_ids'])==row['exploration_count']
            if method=='adaptive' and r: assert row['exploration_count']<=13
            points+=1
            csv_rows.append({**{k:row[k] for k in ['split','domain','method','seed','budget','accuracy','macro_recall','exploration_count','query_seconds','training_seconds']}})
        records[key]=rows
        if split=='original' and seed in [11,22,33] and method in ['random','combined','explore20']:
            old_dir=args.prior/'clip_results/runs/clip_vit_b32'/domain/method/str(seed)
            old=json.loads((old_dir/'metrics.json').read_text())
            for r,row in enumerate(rows):
                assert row['selected_ids']==old[r]['selected_ids']
                assert np.array_equal(np.load(old_dir/f'round_{r:02d}.npz')['probabilities'],np.load(path.parent/f'round_{r:02d}.npz')['probabilities'])
                old_matches+=1
    assert len(records)==315 and points==2835 and old_matches==243
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    limits=threadpool_limits(limits=4)
    trainer=Trainer(features,truth)
    source=np.array(protocol['source_train_ids']); val=np.array(protocol['source_validation_ids'])
    scale=json.loads((args.clip_cache/'features_complete.json').read_text())['zero_shot_logit_scale']
    teacher=softmax(features@np.load(args.clip_cache/'clip_text_features.npy').T*scale/protocol['teacher_temperature'])
    reloads=0; replays=[]
    # Reload every final classifier, not just a selected successful run.
    for (split,domain,method,seed),rows in records.items():
        model=torch.nn.Linear(512,65).cuda()
        model.load_state_dict(torch.load(args.checkpoints/'runs'/split/domain/method/str(seed)/'final.pt',map_location='cuda',weights_only=True))
        saved=np.load(root/'runs'/split/domain/method/str(seed)/'round_08.npz')
        assert np.array_equal(trainer.predict(model,saved['test_ids']),saved['probabilities'])
        reloads+=1
    for split,mapping in protocol['splits'].items():
        for domain in protocol['domains']:
            graph=np.load(root/'graphs'/split/domain/'neighbors.npz')
            ids=np.array(mapping[domain]['train'])
            assert np.array_equal(graph['pool_ids'],ids)
            assert set(graph['neighbors'].ravel()).issubset(ids)
            assert all(i not in near for i,near in zip(ids,graph['neighbors']))
            # Direct sorted-dot-product check of several neighbor rows, with test excluded.
            for pos in [0,len(ids)//2,len(ids)-1]:
                sim=features[ids]@features[ids[pos]]; sim[pos]=-np.inf
                expected=ids[np.argsort(-sim,kind='stable')[:10]]
                assert np.array_equal(expected,graph['neighbors'][pos])
            support=(teacher.argmax(axis=1)[graph['neighbors']]==teacher.argmax(axis=1)[ids,None]).mean(axis=1)
            assert np.array_equal(support,graph['support'])
    # Reproduce full 9-point adaptive trajectories for original split, seed 11, all domains.
    for domain in protocol['domains']:
        split='original'; seed=11; rng=np.random.default_rng(seed)
        graph=np.load(root/'graphs'/split/domain/'neighbors.npz'); ids=graph['pool_ids']
        support=np.zeros(len(features)); support[ids]=graph['support']
        dense=np.zeros(len(features),dtype=bool);dense[ids]=graph['dense']
        pool=ids.copy();labeled=np.array([],dtype=np.int64)
        model,_=trainer.fit(source,[],seed,protocol['classifier'])
        rows=records[(split,domain,'adaptive',seed)]
        for r,row in enumerate(rows):
            if r:
                raw=trainer.predict(model,pool);temp,nll=calibrate(logits(trainer,model,val),truth[val])
                selected,info=acquire('adaptive',features,pool,labeled,raw,softmax(logits(trainer,model,pool)/temp),teacher,support,dense,protocol['teacher_margin_min'],rng)
                assert selected.tolist()==row['selected_ids'] and info['exploration_ids']==row['exploration_ids']
                labeled=np.r_[labeled,selected];pool=pool[~np.isin(pool,selected)]
                model,_=trainer.fit(source,labeled,seed,protocol['classifier'])
            saved=np.load(root/'runs'/split/domain/'adaptive'/str(seed)/f'round_{r:02d}.npz')
            assert np.array_equal(trainer.predict(model,saved['test_ids']),saved['probabilities'])
        replays.append({'domain':domain,'seed':11,'rounds':9,'max_probability_difference':0.})
    methods=protocol['methods'];splits=list(protocol['splits']);seeds=protocol['seeds']; domains=protocol['domains']
    statistics={}; differences={}; ablations={}; stability={}
    for domain in domains:
        statistics[domain]={};differences[domain]={};ablations[domain]={}
        for method in methods:
            groups=[records[(split,domain,method,seed)] for split in splits for seed in seeds]
            acc=np.array([[r['accuracy'] for r in rows] for rows in groups]);auc=np.trapezoid(acc,dx=65,axis=1)/520
            stats={'accuracy_mean':acc.mean(axis=0).tolist(),'accuracy_std':acc.std(axis=0,ddof=1).tolist(),
                   'final_by_run':acc[:,-1].tolist(),'auc_by_run':auc.tolist(),'auc_mean':float(auc.mean()),
                   'macro_recall_final_mean':float(np.mean([rows[-1]['macro_recall'] for rows in groups])),
                   'split_final_mean':acc[:,-1].reshape(3,5).mean(axis=1).tolist(),'split_auc_mean':auc.reshape(3,5).mean(axis=1).tolist(),
                   'exploration_mean_by_round':np.array([[r['exploration_count'] for r in rows] for rows in groups]).mean(axis=0).tolist(),
                   'mean_exploration_count':float(np.mean([r['exploration_count'] for rows in groups for r in rows[1:]])),
                   'zero_exploration_rounds':sum(r['exploration_count']==0 for rows in groups for r in rows[1:]),
                   'mean_query_seconds':float(np.mean([r['query_seconds'] for rows in groups for r in rows[1:]])),
                   'mean_training_seconds':float(np.mean([r['training_seconds'] for rows in groups for r in rows[1:]]))}
            chosen=0;errors=0;teacher_correct=0;conflicts=0;teacher_harmful=0;both_wrong=0
            for rows in groups:
                for row in rows[1:]:
                    mask=np.isin(row['selected_ids'],row['exploration_ids'])
                    pred=np.array(row['pre_predictions'])[mask];yp=np.array(row['selected_labels'])[mask];tp=np.array(row['teacher_predictions'])[mask]
                    chosen+=len(yp);errors+=int((pred!=yp).sum());teacher_correct+=int(((pred!=yp)&(tp==yp)).sum());conflicts+=int((pred!=tp).sum())
                    teacher_harmful+=int(((pred==yp)&(tp!=yp)).sum());both_wrong+=int(((pred!=yp)&(tp!=yp)).sum())
            stats['exploration_diagnostics']={'selected':chosen,'student_error_rate':errors/chosen if chosen else None,
                'teacher_correct_student_wrong_rate':teacher_correct/chosen if chosen else None,'teacher_student_disagreement_rate':conflicts/chosen if chosen else None,
                'teacher_wrong_student_correct_rate':teacher_harmful/chosen if chosen else None,'both_wrong_rate':both_wrong/chosen if chosen else None}
            statistics[domain][method]=stats
        baseline=statistics[domain]['combined']
        for method in methods:
            stat=statistics[domain][method]
            differences[domain][method]={'final':paired(stat['final_by_run'],baseline['final_by_run']),
                 'auc':paired(stat['auc_by_run'],baseline['auc_by_run']),
                 'split_final':paired(stat['split_final_mean'],baseline['split_final_mean']),
                 'split_auc':paired(stat['split_auc_mean'],baseline['split_auc_mean'])}
        for a,b in [('disagreement20','explore20'),('supported20','disagreement20'),('adaptive','supported20')]:
            ablations[domain][a+'_vs_'+b]={'final':paired(statistics[domain][a]['final_by_run'],statistics[domain][b]['final_by_run']),
                    'auc':paired(statistics[domain][a]['auc_by_run'],statistics[domain][b]['auc_by_run'])}
        diff=differences[domain]['adaptive']
        stability[domain]=all(diff[metric]['mean_pp']>0 and diff[metric]['wins']>=10 for metric in ['final','auc']) and diff['split_final']['wins']==3 and diff['split_auc']['wins']==3
    figures=root/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    for domain in domains:
        fig,ax=plt.subplots(figsize=(9,4.8))
        for method in methods:
            mean=np.array(statistics[domain][method]['accuracy_mean'])*100
            ax.plot(np.arange(9)*65,mean,label=NAMES[method],color=COLORS[method],linewidth=2 if method in ['adaptive','combined'] else 1.1,marker='o',markersize=3)
        ax.set(xlabel='Newly labeled target images',ylabel='Test accuracy (%)',title=f'{domain}: mean over 3 overlapping splits x 5 seeds')
        ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(figures/f'curve_{domain}.png',dpi=190);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,metric,title in zip(axes,['final','auc'],['Accuracy at 520','Normalized budget AUC']):
        x=np.arange(3)
        for i,m in enumerate(['explore20','disagreement20','supported20','adaptive','badge']):
            ax.bar(x+(i-2)*.15,[differences[d][m][metric]['mean_pp'] for d in domains],width=.14,label=NAMES[m],color=COLORS[m])
        ax.axhline(0,color='#222222',linewidth=.8);ax.set_xticks(x,domains);ax.set(title=title,ylabel='Difference vs combined (pp)')
    axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(figures/'paired_differences.png',dpi=190);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for d,c in zip(domains,['#3279B7','#BA8E2C','#D65342']):
        ax.plot(np.arange(1,9)*65,statistics[d]['adaptive']['exploration_mean_by_round'][1:],label=d,marker='o',color=c)
    ax.axhline(13,color='#805AA3',linestyle='--',label='Fixed 20%: 13 images')
    ax.set(xlabel='Cumulative labels after query',ylabel='Exploration images in batch of 65',ylim=(0,15),title='Actual adaptive exploration allocation')
    ax.legend();fig.tight_layout();fig.savefig(figures/'exploration_allocation.png',dpi=190);plt.close(fig)
    summary={'main':statistics,'differences_vs_combined':differences,'ablations':ablations,'stability_criterion_met':stability,
             'execution':json.loads((root/'execution_complete.json').read_text()),'benchmark':json.loads((root/'benchmark.json').read_text()),
             'verification':{'runs':315,'budget_points':2835,'original_baseline_points_exact':old_matches,'final_checkpoint_reloads':reloads,
                 'adaptive_full_trajectory_replays':replays,'feature_hashes_unchanged':True,'pool_test_neighbor_isolation':True},
             'split_order':splits,'seed_order':seeds}
    atomic_json(root/'summary.json',summary)
    with (root/'budget_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=csv_rows[0]);writer.writeheader();writer.writerows(csv_rows)
    print(json.dumps({'verified':summary['verification'],'adaptive_vs_combined':{d:differences[d]['adaptive'] for d in domains},'stability':stability},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
