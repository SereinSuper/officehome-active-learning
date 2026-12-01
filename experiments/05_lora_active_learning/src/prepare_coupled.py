"""Cache only the frozen first 11 blocks; benchmark genuine last-block LoRA training."""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch,clip
from PIL import Image
from coupled_model import setup,prefix,Tail,encode,fit,source_head,CONFIG
from run_clip_comparison import atomic_json,sha

def main(args):
    setup();args.cache.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.base_cache/'manifest.json').read_text())
    model,preprocess=clip.load(str(args.weights.resolve()),device='cuda',jit=False)
    model.eval().requires_grad_(False)
    tail=Tail(model.visual).cuda()
    n=len(manifest['records']);source=np.array(manifest['splits']['Product']['train']);val=np.array(manifest['splits']['Product']['test'])
    labels=np.array([r['label'] for r in manifest['records']]);cache_path=args.cache/'prefix_tokens.npy'
    def read(i):
        with Image.open(args.images/manifest['records'][int(i)]['path']) as im:return preprocess(im)
    if not (args.cache/'cache_complete.json').exists():
        dest=np.lib.format.open_memmap(cache_path.with_suffix('.partial.npy'),mode='w+',dtype=np.float16,shape=(n,50,768))
        start=time.perf_counter();equivalence=[]
        with ThreadPoolExecutor(max_workers=4) as ex,torch.inference_mode():
            for begin in range(0,n,64):
                ids=np.arange(begin,min(begin+64,n));pixels=torch.stack(list(ex.map(read,ids))).cuda()
                tokens=prefix(model.visual,pixels);dest[ids]=tokens.cpu().numpy()
                if begin==0:
                    old=torch.nn.functional.normalize(model.encode_image(pixels).float(),dim=1)
                    # Exact original last-block split check before the mixed-precision trainable tail.
                    last=model.visual.transformer.resblocks[-1](tokens.permute(1,0,2))[0]
                    rebuilt=torch.nn.functional.normalize((model.visual.ln_post(last)@model.visual.proj).float(),dim=1)
                    difference=float((old-rebuilt).abs().max());assert difference==0.,difference
                    new=tail(tokens)
                    equivalence={'original_split_max_abs_error':difference,'new_tail_vs_original_max_abs_error':float((old-new).abs().max()),
                                 'new_tail_vs_original_min_cosine':float((old*new).sum(1).min())}
                if begin%2048==0:print(f'Frozen prefix cache {min(begin+64,n)}/{n}',flush=True)
        dest.flush();del dest;cache_path.with_suffix('.partial.npy').replace(cache_path)
        seconds=time.perf_counter()-start
        tokens=np.load(cache_path,mmap_mode='r');frozen=encode(tail,tokens,np.arange(n))
        assert np.isfinite(frozen).all();np.save(args.cache/'frozen_features.npy',frozen)
        atomic_json(args.cache/'cache_complete.json',{'images':n,'shape':[n,50,768],'dtype':'float16','prefix_seconds':seconds,
            'prefix_sha256':sha(cache_path),'features_sha256':sha(args.cache/'frozen_features.npy'),'manifest_sha256':sha(args.base_cache/'manifest.json'),
            'weights_sha256':sha(args.weights),'equivalence':equivalence,'config':CONFIG,
            'precision':'Official FP16 frozen prefix; FP32 master last-block parameters with BF16 autocast; normalized FP32 output; FP32 classifier.',
            'preprocessing':repr(preprocess),'code_sha256':{name:sha(Path(__file__).with_name(name)) for name in ['prepare_coupled.py','coupled_model.py']}})
    else:
        meta=json.loads((args.cache/'cache_complete.json').read_text());assert meta['manifest_sha256']==sha(args.base_cache/'manifest.json')
    # Remove the unused original full model to measure the actual tail-training footprint.
    del model;torch.cuda.empty_cache()
    tokens=np.load(cache_path,mmap_mode='r');frozen=np.load(args.cache/'frozen_features.npy')
    initial=source_head(frozen,labels,source,777)
    pool=np.array(manifest['splits']['Real']['train']);labeled=np.random.default_rng(777).choice(pool,65,replace=False)
    state=tail.adapter_state();rows=[]
    for mode in ['frozen','lora']:
        tail.load_adapter(state);torch.cuda.reset_peak_memory_stats()
        head,epochs,seconds=fit(tail,tokens,frozen,labels,source,labeled,777,initial,mode)
        t=time.perf_counter();updated=encode(tail,tokens,np.r_[source,val,pool]) if mode=='lora' else frozen[np.r_[source,val,pool]]
        refresh=time.perf_counter()-t
        change=float(np.mean(np.linalg.norm(updated-frozen[np.r_[source,val,pool]],axis=1)))
        rows.append({'mode':mode,'training_seconds':seconds,'refresh_seconds':refresh,
            'peak_cuda_mib':torch.cuda.max_memory_allocated()/1024**2,'epochs':epochs,'feature_change_mean_l2':change,**tail.delta_norms()})
        print(json.dumps(rows[-1]),flush=True)
    atomic_json(args.cache/'benchmark.json',{'config':CONFIG,'measurements':rows,'no_target_test_accuracy_evaluated':True,
        'trainable_encoder_parameters':12288,'trainable_head_parameters':33345,'device':torch.cuda.get_device_name(0),
        'estimated_54_run_training_seconds':27*8*sum(r['training_seconds']+r['refresh_seconds'] for r in rows)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=Path('work/officehome_coupled/cache'))
    p.add_argument('--base-cache',type=Path,default=Path('work/officehome_cache'))
    p.add_argument('--weights',type=Path,default=Path('work/officehome_clip/ViT-B-32.pt'))
    p.add_argument('--images',type=Path,default=Path('work/officehome_data/images'))
    main(p.parse_args())
