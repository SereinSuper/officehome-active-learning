"""Measure representative first batches, pool-only label propagation and So400m."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
from pathlib import Path
import time
import warnings

from filelock import FileLock
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
STAGE11=ROOT/'studies/11_siglip_active_learning'
spec=importlib.util.spec_from_file_location('siglip_active_learning',STAGE11/'run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
legacy=prior.legacy
read,write,sha,score=prior.read,prior.write,prior.digest,prior.score
WEIGHT_SHA='810ddc85ac019e6b2738b9130ae3602e41eb093a848a297a0ad296ca1f39dc67'
CONFIG_BLOBS={'config.json':'5c6cb7c81af0bb757dbd3743de9ba10554065220',
              'preprocessor_config.json':'130986149eee6a6fd9a2eb53da12fbc1a415c0e6'}
BUDGETS={'cluster':(65,130,195,260),'propagation':(130,260,390,520),'backbone':(260,520)}
BATCH=8


def context(args):
    manifest,history,features=prior.load(args)
    archive=STAGE11/'results/summary.json'
    baseline=[row for row in read(archive)['results'] if row['arm']=='reliable_scheduled']
    assert len(baseline)==18
    references={(r['split'],r['domain'],r['seed']):r for r in baseline}
    conditions=[]
    for split,domain,seed,pool,test in legacy.groups(history):
        ref=references[split,domain,seed]
        ids=np.asarray([i for r in ref['rows'] for i in r['selected_ids']])
        assert len(set(ids))==520 and set(ids).issubset(pool) and not np.intersect1d(ids,test).size
        conditions.append((split,domain,seed,pool,test,ids,ref))
    protocol=dict(baseline_sha256=sha(archive),manifest_sha256=history['manifest_sha256'],
                  image_features_sha256=history['image_feature_sha256'],
                  text_features_sha256=read(STAGE11/'results/text_encoder.json')['features_sha256'],
                  weights_sha256=WEIGHT_SHA,revision='e8708ab72d125807e45b36fb7d4e0aacbb59f379',
                  code_sha256=sha(Path(__file__)),protocol_md_sha256=sha(Path(__file__).with_name('README.md')),
                  conversion_code_sha256=sha(Path(__file__).with_name('convert_so400m.py')),
                  budgets={k:list(v) for k,v in BUDGETS.items()},batch=BATCH)
    source=history['splits']['original']['Product']
    return manifest,features,conditions,protocol,np.asarray(source['train']),np.asarray(source['test'])


def cluster_rollout(features,teacher,source,source_val,oracle,condition,initial):
    _,_,seed,pool,test,_,_=condition
    x=features[pool].astype(np.float32)
    clusters=KMeans(n_clusters=65,random_state=seed,n_init=5,max_iter=150).fit(x)
    centers=clusters.cluster_centers_[clusters.labels_]
    distances=((x-centers)**2).sum(axis=1)
    representatives=[]
    for label in range(65):
        candidates=np.flatnonzero(clusters.labels_==label)
        assert len(candidates)>0
        representatives.append(pool[candidates[np.argmin(distances[candidates])]])
    first=np.sort(np.asarray(representatives,dtype=np.int64))
    assert len(set(first))==65
    queried=np.empty(0,dtype=np.int64)
    predictions=[]
    selected_batches=[]
    model=initial
    rng=np.random.default_rng(seed)
    for budget in BUDGETS['cluster']:
        available=np.setdiff1d(pool,queried)
        selected=first if budget==65 else prior.acquire('reliable',features,model,teacher,source_val,oracle,available,queried,rng)
        assert len(set(selected))==65 and set(selected).issubset(available)
        queried=np.r_[queried,selected]
        assert not np.intersect1d(queried,test).size
        model=prior.classifier(features,source,queried,oracle,True)
        predictions.append(model.predict(features[test]))
        selected_batches.append(selected.tolist())
    return dict(batches=selected_batches),np.asarray(predictions,dtype=np.int16)


def neighbor_graph(features,pool):
    x=features[pool].astype(np.float32)
    neighbors=NearestNeighbors(n_neighbors=15,metric='cosine',algorithm='brute').fit(x)
    distance,index=neighbors.kneighbors()
    weights=np.exp(-distance/.07)
    weights/=weights.sum(axis=1,keepdims=True)
    offsets=np.arange(0,15*(len(x)+1),15)
    return csr_matrix((weights.ravel(),index.ravel(),offsets),shape=(len(x),len(x)))


def propagate(graph,pool,labeled,oracle,teacher):
    positions=np.argsort(pool)
    anchors=positions[np.searchsorted(pool[positions],labeled)]
    assert np.array_equal(pool[anchors],labeled)
    probabilities=teacher[pool].copy()
    anchor_labels=np.eye(65)[oracle[labeled]]
    probabilities[anchors]=anchor_labels
    for _ in range(20):
        probabilities=.85*(graph@probabilities)+.15*teacher[pool]
        probabilities[anchors]=anchor_labels
    prediction=probabilities.argmax(axis=1)
    confidence=probabilities.max(axis=1)
    accept=(confidence>=.8)&(prediction==teacher[pool].argmax(axis=1))
    accept[anchors]=False
    selected=[]
    for label in range(65):
        eligible=np.flatnonzero(accept & (prediction==label))
        ordered=eligible[np.lexsort((pool[eligible],-confidence[eligible]))]
        selected.extend(ordered[:16])
    selected=np.asarray(selected,dtype=np.int64)
    return pool[selected],prediction[selected]


def train_with_pseudo(features,source,labeled,oracle,pseudo,pseudo_labels):
    if not len(pseudo):
        return prior.classifier(features,source,labeled,oracle,True)
    total=len(source)+len(labeled)
    quota=min(.5,len(labeled)/520)
    ids=np.r_[source,labeled,pseudo]
    weights=total*np.r_[np.full(len(source),(1-quota)/len(source)),
                        np.full(len(labeled),.8*quota/len(labeled)),
                        np.full(len(pseudo),.2*quota/len(pseudo))]
    model=LogisticRegression(C=10,solver='lbfgs',max_iter=2000,tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(features[ids],np.r_[oracle[source],oracle[labeled],pseudo_labels],sample_weight=weights)
    return model


def fixed_label_run(phase,features,teacher,source,oracle,condition,graph):
    _,_,_,pool,test,ids,_=condition
    predictions=[]
    pseudo_records=[]
    for budget in BUDGETS[phase]:
        labeled=ids[:budget]
        if phase=='propagation':
            pseudo,pseudo_labels=propagate(graph,pool,labeled,oracle,teacher)
            assert not np.intersect1d(pseudo,np.r_[labeled,test]).size
            model=train_with_pseudo(features,source,labeled,oracle,pseudo,pseudo_labels)
            pseudo_records.append(dict(ids=pseudo.tolist(),labels=pseudo_labels.tolist()))
        else:
            model=prior.classifier(features,source,labeled,oracle,True)
        predictions.append(model.predict(features[test]))
    return dict(pseudo=pseudo_records),np.asarray(predictions,dtype=np.int16)


def encode(model_dir,manifest,source,conditions,protocol,out,paths,vision_archive=None):
    file=out/'so400m_features.npy'
    marker=out/'so400m_encoder.json'
    if marker.exists():
        meta=read(marker)
        assert meta['feature_sha256']==sha(file) and meta['protocol_sha256']==sha(out/'protocol.json')
        return np.load(file).astype(np.float64)
    assert model_dir is not None
    for name,expected in CONFIG_BLOBS.items():
        raw=(model_dir/name).read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==expected
    from PIL import Image
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import SiglipImageProcessor,SiglipVisionConfig,SiglipVisionModel
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    config=SiglipVisionConfig.from_dict(read(model_dir/'config.json')['vision_config'])
    model=SiglipVisionModel(config)
    if vision_archive is None:
        weights=model_dir/'model.safetensors'
        assert sha(weights)==WEIGHT_SHA
        with safe_open(weights,framework='pt',device='cpu') as handle:
            model.load_state_dict({k:handle.get_tensor(k) for k in handle.keys() if k.startswith('vision_model.')},strict=True)
        weight_source=dict(format='official_huggingface_safetensors',sha256=WEIGHT_SHA)
    else:
        from convert_so400m import VISION_MANIFEST_SHA256,convert
        tensors={key:torch.from_numpy(value) for key,value in convert(vision_archive).items()}
        model.load_state_dict(tensors,strict=True)
        del tensors
        weight_source=dict(format='official_google_big_vision_npz',sha256=sha(vision_archive),
                           visual_manifest_sha256=VISION_MANIFEST_SHA256,generation='1739813386935103')
    model.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16)
    processor=SiglipImageProcessor.from_pretrained(model_dir,local_files_only=True)
    records=manifest['records']
    needed=np.unique(np.concatenate([source]+[np.r_[c[4],c[5]] for c in conditions]))
    features=np.zeros((len(records),config.hidden_size),dtype=np.float32)

    def image(index):
        with Image.open(paths['data']/'images'/records[index]['path']) as im:
            return im.convert('RGB')

    def extract(indices,pool,output=None):
        for offset in range(0,len(indices),BATCH):
            ids=indices[offset:offset+BATCH]
            frames=list(pool.map(image,ids))
            pixels=processor(images=frames,return_tensors='pt')['pixel_values'].to(device='cuda',dtype=torch.float16)
            vectors=torch.nn.functional.normalize(model(pixel_values=pixels).pooler_output.float(),dim=1).cpu().numpy()
            if output is not None:
                output[ids]=vectors
                if offset%1024==0:
                    print(f'So400m encoded {min(offset+BATCH,len(indices))}/{len(indices)}',flush=True)
        torch.cuda.synchronize()

    with ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
        extract(source[:BATCH],pool)
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        extract(source[:128],pool)
        benchmark=time.perf_counter()-started
        memory=torch.cuda.max_memory_allocated()/2**20
        print(f'So400m benchmark 128 images in {benchmark:.2f}s, peak {memory:.1f} MiB allocated',flush=True)
        started=time.perf_counter()
        extract(needed,pool,features)
        seconds=time.perf_counter()-started
    assert np.isfinite(features).all() and np.allclose(np.linalg.norm(features[needed],axis=1),1,atol=2e-6)
    legacy.arr_save(file,features)
    write(marker,dict(feature_sha256=sha(file),protocol_sha256=sha(out/'protocol.json'),
                      images=len(needed),dimensions=config.hidden_size,extraction_seconds=seconds,
                      benchmark_seconds=benchmark,peak_cuda_allocated_mib=memory,
                      batch=BATCH,device=torch.cuda.get_device_name(),transformers=transformers.__version__,
                      weight_source=weight_source))
    return features.astype(np.float64)


def run_cases(phase,features,teacher,conditions,source,source_val,oracle,out,audit=False):
    initial=prior.classifier(features,source,np.empty(0,dtype=int),oracle,True) if phase=='cluster' else None
    graph_cache={}
    count=0
    for condition in conditions:
        split,domain,seed,pool,_,_,_=condition
        folder=out/'runs'/phase/split/domain/str(seed)
        marker=folder/'case.json'
        if audit:
            if seed!=41:
                continue
        elif marker.exists():
            continue
        if phase=='cluster':
            data,array=cluster_rollout(features,teacher,source,source_val,oracle,condition,initial)
        else:
            key=(split,domain)
            if phase=='propagation' and key not in graph_cache:
                graph_cache[key]=neighbor_graph(features,pool)
            data,array=fixed_label_run(phase,features,teacher,source,oracle,condition,graph_cache.get(key))
        if audit:
            saved=read(marker)
            assert all(saved[key]==value for key,value in data.items())
            assert np.array_equal(array,np.load(folder/'prediction.npy'))
        else:
            folder.mkdir(parents=True,exist_ok=True)
            legacy.arr_save(folder/'prediction.npy',array)
            write(marker,dict(data,prediction_sha256=sha(folder/'prediction.npy')))
        count+=1
        print(phase,split,domain,seed,'replayed' if audit else 'done',flush=True)
    return count


def measure(phase,conditions,oracle,out):
    rows=[]
    for split,domain,seed,pool,test,ids,reference in conditions:
        folder=out/'runs'/phase/split/domain/str(seed)
        saved=read(folder/'case.json')
        path=folder/'prediction.npy'
        assert sha(path)==saved['prediction_sha256']
        array=np.load(path)
        assert array.shape==(len(BUDGETS[phase]),len(test))
        truth=oracle[test]
        for index,(budget,prediction) in enumerate(zip(BUDGETS[phase],array)):
            additional={}
            if phase=='cluster':
                all_ids=[i for batch in saved['batches'][:index+1] for i in batch]
                assert len(all_ids)==len(set(all_ids))==budget and set(all_ids).issubset(pool)
                additional=dict(coverage=len(set(oracle[all_ids])),base_coverage=len(set(oracle[ids[:budget]])))
            if phase=='propagation':
                pseudo=saved['pseudo'][index]
                assert set(pseudo['ids']).issubset(pool) and not set(pseudo['ids']).intersection(ids[:budget])
                additional=dict(pseudo_count=len(pseudo['ids']))
            rows.append(dict(split=split,domain=domain,seed=seed,budget=budget,
                             baseline={k:reference['rows'][budget//65][k] for k in ('accuracy','macro_recall')},
                             baseline_520=reference['accuracy'],new=score(prediction,truth),**additional))
        if phase=='cluster':
            score0=reference['rows'][0]['accuracy']
            candidate=[score0]+[row['new']['accuracy'] for row in rows[-4:]]
            original=[score0]+[row['baseline']['accuracy'] for row in rows[-4:]]
            rows.append(dict(split=split,domain=domain,seed=seed,budget='auc',baseline={'accuracy':float(np.trapezoid(original)/4)},
                             new={'accuracy':float(np.trapezoid(candidate)/4)}))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['cpu','backbone','audit'])
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--vision-archive',type=Path,help='Official Google Big Vision NPZ or its verified visual subset')
    parser.add_argument('--use-local',action='store_true')
    args=parser.parse_args()
    out=args.artifact_root/'study12';out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/f'.{args.phase}.lock',timeout=0),threadpool_limits(limits=4):
        manifest,features,conditions,protocol,source,source_val=context(args)
        with FileLock(out/'.protocol.lock'):
            marker=out/'protocol.json'
            if marker.exists():
                assert read(marker)==protocol
            else:
                write(marker,protocol)
        oracle=np.asarray([record['label'] for record in manifest['records']])
        if args.phase in ('cpu','audit'):
            path=args.artifact_root/'study11/text_features.npy'
            assert sha(path)==protocol['text_features_sha256']
            meta=read(STAGE11/'results/text_encoder.json')
            logits=features@np.load(path).T*meta['scale']+meta['bias']
            t,_=legacy.calibrate(logits[source_val],oracle[source_val])
            teacher=legacy.softmax(logits/t)
        else:
            teacher=None
        phases={'cpu':('cluster','propagation'),'backbone':('backbone',),'audit':tuple(BUDGETS)}[args.phase]
        total=0
        for phase in phases:
            started=time.perf_counter()
            x=features
            if phase=='backbone':
                if args.phase=='audit':
                    assert (out/'so400m_encoder.json').exists()
                paths=legacy.inputs(ROOT,args.artifact_root,args.use_local)
                x=encode(args.model_dir,manifest,source,conditions,protocol,out,paths,args.vision_archive)
            audit=args.phase=='audit'
            total+=run_cases(phase,x,teacher,conditions,source,source_val,oracle,out,audit)
            results=measure(phase,conditions,oracle,out)
            if audit:
                assert results==read(out/f'{phase}.json')['rows']
            else:
                write(out/f'{phase}.json',dict(rows=results,seconds=time.perf_counter()-started))
            print(phase,'verified' if audit else 'complete',flush=True)
        if args.phase=='audit':
            assert total==18
            write(out/'audit.json',dict(passed=True,representative_conditions=total,accuracy_points=180,curve_areas=18))


if __name__=='__main__':
    main()
