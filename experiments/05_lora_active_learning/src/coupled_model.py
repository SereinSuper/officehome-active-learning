"""Last visual block Q/V LoRA; fixed prefix caching preserves actual encoder training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CONFIG=dict(rank=4,alpha=8,epochs=3,batch_per_domain=32,head_lr=.001,
            lora_lr=.0001,weight_decay=.0001,grad_clip=1.,source_head_steps=200,
            source_head_lr=.03,inference_batch=128)

def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def prefix(visual,pixels):
    x=visual.conv1(pixels.to(visual.conv1.weight.dtype))
    x=x.reshape(x.shape[0],x.shape[1],-1).permute(0,2,1)
    cls=visual.class_embedding.to(x.dtype)+torch.zeros(x.shape[0],1,x.shape[-1],device=x.device,dtype=x.dtype)
    x=visual.ln_pre(torch.cat([cls,x],dim=1)+visual.positional_embedding.to(x.dtype))
    x=visual.transformer.resblocks[:-1](x.permute(1,0,2))
    return x.permute(1,0,2).contiguous()

class Tail(nn.Module):
    def __init__(self,visual,seed=11):
        super().__init__()
        self.block=copy.deepcopy(visual.transformer.resblocks[-1]).float()
        self.ln_post=copy.deepcopy(visual.ln_post).float()
        self.proj=nn.Parameter(visual.proj.detach().float().clone(),requires_grad=False)
        self.requires_grad_(False)
        torch.manual_seed(seed)
        width=self.block.attn.embed_dim;r=CONFIG['rank']
        self.q_A=nn.Parameter(torch.empty(r,width,device=self.proj.device))
        self.q_B=nn.Parameter(torch.zeros(width,r,device=self.proj.device))
        self.v_A=nn.Parameter(torch.empty(r,width,device=self.proj.device))
        self.v_B=nn.Parameter(torch.zeros(width,r,device=self.proj.device))
        nn.init.kaiming_uniform_(self.q_A,a=math.sqrt(5));nn.init.kaiming_uniform_(self.v_A,a=math.sqrt(5))
        self.scale=CONFIG['alpha']/r

    def forward(self,tokens):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=tokens.float().permute(1,0,2)
            z=self.block.ln_1(x);a=self.block.attn
            dq=self.q_B@self.q_A*self.scale;dv=self.v_B@self.v_A*self.scale
            weight=a.in_proj_weight+torch.cat([dq,torch.zeros_like(dq),dv],dim=0)
            attention=F.multi_head_attention_forward(z,z,z,a.embed_dim,a.num_heads,weight,
                a.in_proj_bias,a.bias_k,a.bias_v,a.add_zero_attn,0.,a.out_proj.weight,
                a.out_proj.bias,training=self.training,need_weights=False)[0]
            x=x+attention
            x=x+self.block.mlp(self.block.ln_2(x))
            features=self.ln_post(x[0])@self.proj
        return F.normalize(features.float(),dim=1)

    def adapter_state(self):
        return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if n in ['q_A','q_B','v_A','v_B']}

    def load_adapter(self,state):
        with torch.no_grad():
            for n,p in self.named_parameters():
                if n in state:p.copy_(state[n].to(p))

    def delta_norms(self):
        with torch.no_grad():
            return {'q_delta_norm':float((self.q_B@self.q_A*self.scale).norm()),
                    'v_delta_norm':float((self.v_B@self.v_A*self.scale).norm())}

def encode(tail,tokens,ids,batch=128):
    tail.eval();features=[]
    with torch.inference_mode():
        for start in range(0,len(ids),batch):
            x=torch.from_numpy(np.array(tokens[ids[start:start+batch]],copy=True)).cuda()
            features.append(tail(x).cpu().numpy())
    return np.concatenate(features)

def source_head(features,labels,source,seed):
    torch.manual_seed(seed)
    head=nn.Linear(512,65).cuda()
    x=torch.as_tensor(features[source],device='cuda');y=torch.as_tensor(labels[source],device='cuda')
    opt=torch.optim.Adam(head.parameters(),lr=CONFIG['source_head_lr'],weight_decay=CONFIG['weight_decay'])
    for _ in range(CONFIG['source_head_steps']):
        opt.zero_grad(set_to_none=True);F.cross_entropy(head(x),y).backward();opt.step()
    return {n:v.detach().cpu().clone() for n,v in head.state_dict().items()}

def fit(tail,tokens,frozen,labels,source,labeled,seed,initial,mode):
    # Reset at each label budget: a comparison of selected sets, not unequal training histories.
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    head=nn.Linear(512,65).cuda();head.load_state_dict(initial)
    train_lora=mode=='lora'
    for n,p in tail.named_parameters():p.requires_grad_(train_lora and n in ['q_A','q_B','v_A','v_B'])
    parameters=[{'params':head.parameters(),'lr':CONFIG['head_lr']}]
    if train_lora:parameters.append({'params':[p for p in tail.parameters() if p.requires_grad],'lr':CONFIG['lora_lr']})
    opt=torch.optim.AdamW(parameters,weight_decay=CONFIG['weight_decay'])
    rng=np.random.default_rng(seed);b=CONFIG['batch_per_domain'];rows=[]
    fixed=torch.as_tensor(frozen,device='cuda') if not train_lora else None
    torch.cuda.synchronize();started=time.perf_counter()
    tail.train();head.train()
    for epoch in range(CONFIG['epochs']):
        order=rng.permutation(source);losses=[];source_losses=[];target_losses=[]
        for start in range(0,len(order),b):
            src=order[start:start+b];tar=rng.choice(labeled,len(src),replace=True)
            ids=np.r_[src,tar]
            x=tail(torch.from_numpy(np.array(tokens[ids],copy=True)).cuda()) if train_lora else fixed[ids]
            logits=head(x);truth=torch.as_tensor(labels[ids],device='cuda')
            sl=F.cross_entropy(logits[:len(src)],truth[:len(src)])
            tl=F.cross_entropy(logits[len(src):],truth[len(src):]);loss=(sl+tl)*.5
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group['params']],CONFIG['grad_clip'])
            opt.step();losses.append(float(loss.detach()));source_losses.append(float(sl.detach()));target_losses.append(float(tl.detach()))
        rows.append({'epoch':epoch+1,'steps':len(losses),'loss':float(np.mean(losses)),
                     'source_loss':float(np.mean(source_losses)),'target_loss':float(np.mean(target_losses))})
    torch.cuda.synchronize()
    return head.eval(),rows,time.perf_counter()-started

def logits(head,features,ids):
    with torch.inference_mode():return head(torch.as_tensor(features[ids],device='cuda')).cpu().numpy()
