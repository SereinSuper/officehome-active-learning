"""Fixed-label capacity screen: validation-only selection, no target test evaluation."""
import argparse, copy, hashlib, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/05_lora_active_learning/src'))
import numpy as np
import torch, clip
from torch import nn
from torch.nn import functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from coupled_model import CONFIG, Tail, setup, source_head, encode, logits, fit as legacy_fit

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.partial.json');q.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8');q.replace(p)
def adapter_name(n):return n.split('.')[-1] in ['q_A','q_B','v_A','v_B']

class MultiTail(nn.Module):
    def __init__(self,visual,depth,seed):
        super().__init__()
        self.blocks=nn.ModuleList(copy.deepcopy(visual.transformer.resblocks[-depth:]).float())
        self.ln_post=copy.deepcopy(visual.ln_post).float()
        self.proj=nn.Parameter(visual.proj.detach().float().clone(),requires_grad=False)
        self.requires_grad_(False);torch.manual_seed(seed)
        for b in self.blocks:
            w=b.attn.embed_dim
            for part in ['q','v']:
                a=nn.Parameter(torch.empty(4,w,device=self.proj.device));nn.init.kaiming_uniform_(a,a=math.sqrt(5))
                setattr(b,part+'_A',a);setattr(b,part+'_B',nn.Parameter(torch.zeros(w,4,device=self.proj.device)))
    def forward(self,tokens):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=tokens.float().permute(1,0,2)
            for b in self.blocks:
                z=b.ln_1(x);a=b.attn;dq=b.q_B@b.q_A*2;dv=b.v_B@b.v_A*2
                w=a.in_proj_weight+torch.cat([dq,torch.zeros_like(dq),dv])
                y=F.multi_head_attention_forward(z,z,z,a.embed_dim,a.num_heads,w,a.in_proj_bias,a.bias_k,a.bias_v,a.add_zero_attn,0.,a.out_proj.weight,a.out_proj.bias,training=self.training,need_weights=False)[0]
                x=x+y;x=x+b.mlp(b.ln_2(x))
            x=self.ln_post(x[0])@self.proj
        return F.normalize(x.float(),dim=1)

def memory_prob(features,train,labels,validation):
    similarities=features[validation]@features[train].T
    k=min(32,len(train));positions=np.argsort(-similarities,axis=1,kind='stable')[:,:k]
    values=np.take_along_axis(similarities,positions,axis=1)
    weights=np.exp((values-values.max(1,keepdims=True))/.05)
    p=np.zeros((len(validation),65),dtype=np.float64)
    for i in range(len(p)):np.add.at(p[i],labels[train[positions[i]]],weights[i])
    return p/p.sum(1,keepdims=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--use-local',action='store_true');p.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','pilot','confirm']:g.add_argument('--'+name,action='store_true')
    args=p.parse_args();setup();out=args.artifact_root.resolve()/'study07';out.mkdir(parents=True,exist_ok=True)
    paths=dict(base_cache=args.artifact_root/'cache/base',clip_cache=args.artifact_root/'cache/clip',coupled_cache=args.artifact_root/'cache/coupled',data=args.artifact_root/'data')
    if args.use_local:paths.update({k:Path(v) for k,v in read(ROOT/'local_paths.json')['inputs'].items()})
    manifest=read(paths['base_cache']/'manifest.json');old=read(paths['coupled_cache']/'cache_complete.json')
    prior=read(paths.get('adaptive_prior',args.artifact_root/'replays/04_semantic_exploration')/'adaptive_results/protocol.json')['splits']['original']
    assert all(manifest['splits'][d]==prior[d] for d in manifest['splits'])
    manifest['splits']=prior
    assert old['manifest_sha256']==sha(paths['base_cache']/'manifest.json')
    weights=paths['clip_cache']/'ViT-B-32.pt';assert sha(weights)==old['weights_sha256']
    for name,key in [('prefix_tokens.npy','prefix_sha256'),('frozen_features.npy','features_sha256')]:assert sha(paths['coupled_cache']/name)==old[key]
    protocol=dict(code_sha256=sha(Path(__file__)),registration_sha256=sha(Path(__file__).with_name('README.md')),manifest_sha256=old['manifest_sha256'],weights_sha256=old['weights_sha256'],budgets=[130,260,520],depths=[1,2,3],epochs=[3,6,12],validation_fraction=.2,test_evaluation=False)
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol,'Protocol changed'
    else:save(out/'protocol.json',protocol)
    model,preprocess=clip.load(str(weights.resolve()),device='cuda',jit=False);model.eval().requires_grad_(False)
    visual=model.visual;n=len(manifest['records'])
    if args.prepare:
        began=time.perf_counter();checks=[]
        def image(i):
            with Image.open(paths['data']/'images'/manifest['records'][i]['path']) as im:return preprocess(im)
        if not (out/'cache.json').exists():
            arrays={d:np.lib.format.open_memmap(out/f'depth{d}.partial.npy',mode='w+',dtype=np.float16,shape=(n,50,768)) for d in [2,3]}
            with ThreadPoolExecutor(max_workers=4) as ex,torch.inference_mode():
                for start in range(0,n,64):
                    ids=list(range(start,min(start+64,n)));pixels=torch.stack(list(ex.map(image,ids))).cuda()
                    x=visual.conv1(pixels.to(visual.conv1.weight.dtype));x=x.reshape(len(ids),x.shape[1],-1).permute(0,2,1)
                    cls=visual.class_embedding.to(x.dtype)+torch.zeros(len(ids),1,x.shape[-1],device='cuda',dtype=x.dtype)
                    x=visual.ln_pre(torch.cat([cls,x],1)+visual.positional_embedding.to(x.dtype)).permute(1,0,2)
                    for index,block in enumerate(visual.transformer.resblocks):
                        x=block(x)
                        if index in [8,9]: arrays[11-index][ids]=x.permute(1,0,2).cpu().numpy()
                    if start==0:
                        expected=F.normalize(model.encode_image(pixels).float(),dim=1)
                        rebuilt=F.normalize((visual.ln_post(x[0])@visual.proj).float(),dim=1)
                        assert torch.equal(expected,rebuilt)
                        for d in [2,3]:
                            tail=MultiTail(visual,d,11).cuda().eval()
                            got=tail(torch.from_numpy(np.array(arrays[d][ids],copy=True)).cuda())
                            cosine=float((expected*got).sum(1).min());assert cosine>.999
                            checks.append(dict(depth=d,min_cosine=cosine,max_abs_error=float((expected-got).abs().max())))
                    if start%2048==0:print('cache',start,n,flush=True)
            for d,a in arrays.items():a.flush()
            arrays.clear()
            # Close mmap handles before renaming on Windows.
            del a
            import gc;gc.collect()
            for d in [2,3]:(out/f'depth{d}.partial.npy').replace(out/f'depth{d}.npy')
            save(out/'cache.json',dict(seconds=time.perf_counter()-began,checks=checks,sha256={str(d):sha(out/f'depth{d}.npy') for d in [2,3]}))
        print(json.dumps(read(out/'cache.json')),flush=True);return
    meta=read(out/'cache.json')
    for d in [2,3]:assert sha(out/f'depth{d}.npy')==meta['sha256'][str(d)]
    frozen=np.load(paths['coupled_cache']/'frozen_features.npy')
    source=np.array(manifest['splits']['Product']['train'])
    # Label access is restricted to source and explicitly budgeted pool IDs below.
    source_labels=np.full(n,-1,dtype=np.int64)
    for i in source:source_labels[i]=manifest['records'][i]['label']
    phase='pilot' if args.pilot else 'confirm';seeds=[11] if args.pilot else [22,33]
    winner=None
    if args.confirm:
        decision=read(out/'pilot_summary.json')
        if not decision['expand']:print('Pilot gate failed: confirmation not run',flush=True);return
        winner=decision['winner']
    result=[];started=time.perf_counter()
    for seed in seeds:
      initial=source_head(frozen,source_labels,source,seed)
      for domain in ['Real','Clipart','Art']:
        pool=np.array(manifest['splits'][domain]['train']);test=set(manifest['splits'][domain]['test'])
        order=np.random.default_rng(seed+700).permutation(pool)
        for budget in [130,260,520]:
          selected=order[:budget];nv=budget//5;train=selected[:-nv];val=selected[-nv:]
          assert not test.intersection(selected) and not set(train).intersection(val)
          known=source_labels.copy()
          for i in train:known[i]=manifest['records'][i]['label']
          truth=np.array([manifest['records'][i]['label'] for i in val])
          assert np.all(known[val]==-1)
          depths=[1,2,3] if args.pilot else sorted({1,int(winner.split('_')[0][1:])})
          for depth in depths:
            run=out/phase/domain/str(seed)/str(budget)/f'd{depth}';run.mkdir(parents=True,exist_ok=True)
            if (run/'metrics.json').exists():result+=read(run/'metrics.json');continue
            tail=Tail(visual,seed).cuda() if depth==1 else MultiTail(visual,depth,seed).cuda()
            tokens=np.load(paths['coupled_cache']/'prefix_tokens.npy' if depth==1 else out/f'depth{depth}.npy',mmap_mode='r')
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            head=nn.Linear(512,65).cuda();head.load_state_dict(initial)
            for name,param in tail.named_parameters():param.requires_grad_(adapter_name(name))
            fixed={name:param.detach().cpu().clone() for name,param in tail.named_parameters() if not param.requires_grad}
            opt=torch.optim.AdamW([dict(params=head.parameters(),lr=.001),dict(params=[v for v in tail.parameters() if v.requires_grad],lr=.0001)],weight_decay=.0001)
            rng=np.random.default_rng(seed);rows=[];train_seconds=0.;peak=0
            max_epoch=12 if args.pilot else max(3,int(winner.split('_')[1][1:]))
            for epoch in range(1,max_epoch+1):
              tail.train();head.train();torch.cuda.synchronize();t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
              order_src=rng.permutation(source)
              for start in range(0,len(source),32):
                src=order_src[start:start+32];tar=rng.choice(train,len(src),replace=True);ids=np.r_[src,tar]
                scores=head(tail(torch.from_numpy(np.array(tokens[ids],copy=True)).cuda()))
                target=torch.as_tensor(known[ids],device='cuda');loss=.5*(F.cross_entropy(scores[:len(src)],target[:len(src)])+F.cross_entropy(scores[len(src):],target[len(src):]))
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_([v for group in opt.param_groups for v in group['params']],1.);opt.step()
              torch.cuda.synchronize();train_seconds+=time.perf_counter()-t;peak=max(peak,torch.cuda.max_memory_allocated()/1024**2)
              if epoch not in [3,6,12]:continue
              features=encode(tail,tokens,val);head.eval()
              with torch.inference_mode():prob=torch.softmax(head(torch.as_tensor(features,device='cuda')),1).cpu().numpy()
              state={name:param.detach().cpu().clone() for name,param in tail.named_parameters() if adapter_name(name)}
              checkpoint=dict(head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},adapter=state)
              torch.save(checkpoint,run/f'e{epoch}.pt')
              # Reload into an independent module and recompute predictions exactly.
              reload_tail=Tail(visual,seed).cuda() if depth==1 else MultiTail(visual,depth,seed).cuda()
              saved=torch.load(run/f'e{epoch}.pt',weights_only=True,map_location='cpu')
              with torch.no_grad():
                for name,param in reload_tail.named_parameters():
                    if name in saved['adapter']:param.copy_(saved['adapter'][name].to(param))
              reload_head=nn.Linear(512,65).cuda();reload_head.load_state_dict(saved['head'])
              rebuilt=encode(reload_tail,tokens,val)
              with torch.inference_mode():check=torch.softmax(reload_head(torch.as_tensor(rebuilt,device='cuda')),1).cpu().numpy()
              assert np.array_equal(prob,check)
              del reload_tail,reload_head
              np.savez_compressed(run/f'e{epoch}.npz',probabilities=prob,validation_ids=val,truth=truth,training_ids=train)
              row=dict(domain=domain,seed=seed,budget=budget,candidate=f'd{depth}_e{epoch}',accuracy=float((prob.argmax(1)==truth).mean()),training_seconds=train_seconds,peak_cuda_mib=peak,reload_exact=True,train_ids=train.tolist(),validation_ids=val.tolist())
              rows.append(row)
              if depth==1 and epoch==3:
                features_all=frozen.copy();features_all[np.r_[train,val]]=encode(tail,tokens,np.r_[train,val])
                memory=memory_prob(features_all,train,known,val);mixed=(prob+memory)*.5
                np.savez_compressed(run/'memory.npz',probabilities=mixed,validation_ids=val,truth=truth,training_ids=train)
                rows.append(dict(row,candidate='d1_e3_memory',accuracy=float((mixed.argmax(1)==truth).mean())))
              print(phase,domain,seed,budget,row['candidate'],round(row['accuracy'],4),round(train_seconds,1),'s',flush=True)
            assert all(torch.equal(param.detach().cpu(),fixed[name]) for name,param in tail.named_parameters() if name in fixed)
            save(run/'metrics.json',rows);result+=rows
            del tail,head,opt;torch.cuda.empty_cache()
    candidates=sorted({r['candidate'] for r in result})
    means={c:float(np.mean([r['accuracy'] for r in result if r['candidate']==c])) for c in candidates}
    chosen=max(candidates,key=lambda c:(means[c],-int(c.split('_')[0][1:])*int(c.split('_')[1][1:]),c=='d1_e3')) if args.pilot else winner
    pairs=[]
    for row in result:
        if row['candidate']!=chosen:continue
        base=next(r for r in result if r['candidate']=='d1_e3' and all(r[k]==row[k] for k in ['domain','seed','budget']))
        pairs.append(dict(domain=row['domain'],seed=row['seed'],budget=row['budget'],delta_pp=(row['accuracy']-base['accuracy'])*100))
    domains={d:float(np.mean([r['delta_pp'] for r in pairs if r['domain']==d])) for d in ['Real','Clipart','Art']}
    delta=float(np.mean([r['delta_pp'] for r in pairs]));gate=delta>=(2 if args.pilot else 1) and sum(v>0 for v in domains.values())>=2 and min(domains.values())>=-2
    summary=dict(phase=phase,winner=chosen,means=means,delta_pp=delta,domain_delta_pp=domains,pairs=pairs,expand=bool(gate),rows=result,wall_seconds=time.perf_counter()-started,test_evaluated=False)
    save(out/f'{phase}_summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='rows'}),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
