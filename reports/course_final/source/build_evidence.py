"""Collect auditable workload counts and the scoped evidence used in the talk."""
import argparse,json
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('--out',type=Path,default=Path('output'));a=p.parse_args()
r=a.repo; a.out.mkdir(parents=True,exist_ok=True)
def read(rel):return json.loads((r/rel).read_text(encoding='utf-8'))
counts=[]
for stage in sorted((r/'experiments').iterdir()):
    path=stage/'provenance.json'
    if path.exists():counts.append({'stage':stage.name,'trajectories':json.loads(path.read_text(encoding='utf-8'))['expected_runs']})
assert [x['trajectories'] for x in counts]==[36,84,54,315,54,108]
stage09=read('studies/09_backbone_active_learning/results/summary.json')['results']['trajectories']
stage11=read('studies/11_siglip_active_learning/results/summary.json')['results']
rows=read('studies/13_so400m_active/results/metrics.json')
keys={(x['arm'],x['split'],x['domain'],x['seed']) for x in rows if x['arm'] in ['combined','reliable','cluster']}
assert len(stage09)==108 and len(stage11)==72 and len(keys)==54
for arm,split,domain,seed in keys:
    assert sorted(x['budget'] for x in rows if (x['arm'],x['split'],x['domain'],x['seed'])==(arm,split,domain,seed))==list(range(65,521,65))
work=[['01–03','基线、ResNet 微调、冻结 CLIP',sum(x['trajectories'] for x in counts[:3])],['04–06','语义探索、LoRA、可靠性与伪标签消融',sum(x['trajectories'] for x in counts[3:])],['09','两种 CLIP 骨干 × 三种选样',len(stage09)],['11','SigLIP 2 四种闭环方案',len(stage11)],['13','So400m 三种自主选样',len(keys)]]
assert sum(x[2] for x in work)==885
historical=(r/'docs/cumulative_accuracy_summary.md').read_text(encoding='utf-8')
for value in ['63.43','94.85','31.42','31.18','0.08','0.16','4.11']:assert value in historical
result={'workload':work,'trajectory_total':885,'rows':rows,'historical':{'categories':['实拍图','剪贴画','两域平均'],'baseline':[76.33,50.53,63.43],'siglip':[96.36,93.34,94.85],'scope':'原始划分，两目标域，每域520张。各阶段三个种子，种子与训练设置有变化。','source':'docs/cumulative_accuracy_summary.md'},'workload_boundary':'跨阶段归档运行数量，含基线、对照与重复种子，不是独立实验数或人工工时。第07、08、10、12阶段的非轨迹实验未计入。'}
(a.out/'presentation_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('Verified 885 archived trajectories and 54 complete So400m acquisition trajectories.')
