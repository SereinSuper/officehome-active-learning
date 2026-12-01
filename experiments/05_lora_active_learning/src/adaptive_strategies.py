"""Label-blind semantic-disagreement acquisition and exact factorized BADGE."""
import numpy as np
from strategies import select_batch, cover, entropy

METHODS = ['random','combined','explore20','disagreement20','supported20','adaptive','badge']
RULE = dict(neighbors=10, support_min=.6, density_quantile=.1,
            js_min=.05, max_exploration_fraction=.2, margin_source_quantile=.25,
            candidate_multiplier=5, temperature_grid=np.geomspace(.25,4,9).tolist())


def softmax(logits):
    x=np.asarray(logits,dtype=np.float64)
    e=np.exp(x-x.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def calibrate(logits, labels):
    trials=[]
    for temperature in RULE['temperature_grid']:
        p=softmax(logits/temperature)
        trials.append((float(-np.log(np.clip(p[np.arange(len(labels)),labels],1e-15,1)).mean()),temperature))
    nll,temperature=min(trials)
    return temperature,nll


def js_divergence(p,q):
    m=(p+q)*.5
    return .5*np.sum(p*np.log(np.clip(p,1e-15,1)/np.clip(m,1e-15,1)),axis=1)+.5*np.sum(q*np.log(np.clip(q,1e-15,1)/np.clip(m,1e-15,1)),axis=1)


def neighborhood(features, ids, teacher_p):
    """Neighbors come only from the initial training pool, never from test images."""
    f=features[ids]
    neighbors=[]; densities=[]
    k=RULE['neighbors']
    for start in range(0,len(ids),256):
        sim=f[start:start+256]@f.T
        sim[np.arange(len(sim)),np.arange(start,start+len(sim))]=-np.inf
        near=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        neighbors.append(ids[near])
        densities.append(np.take_along_axis(sim,near,axis=1).mean(axis=1))
    neighbors=np.concatenate(neighbors); densities=np.concatenate(densities)
    predicted=teacher_p.argmax(axis=1)
    support=(predicted[neighbors] == predicted[ids,None]).mean(axis=1)
    full_support=np.zeros(len(features)); full_dense=np.zeros(len(features),dtype=bool)
    full_support[ids]=support
    cutoff=float(np.quantile(densities,RULE['density_quantile']))
    full_dense[ids]=densities>=cutoff
    return full_support,full_dense,neighbors,densities,cutoff


def badge(features,pool,p,count,rng):
    """k-means++ on last-layer pseudo-label gradients; bias feature included."""
    f=np.column_stack((features[pool],np.ones(len(pool),dtype=np.float32)))
    residual=p.astype(np.float64).copy()
    residual[np.arange(len(p)),p.argmax(axis=1)]-=1
    norm=(f*f).sum(axis=1)*(residual*residual).sum(axis=1)
    available=np.ones(len(pool),dtype=bool)
    distance=np.full(len(pool),np.inf)
    selected=[]; index=int(np.argmax(norm))
    for step in range(count):
        if step:
            weights=np.where(available,np.maximum(distance,0),0)
            if weights.sum()<=1e-20:
                index=int(rng.choice(np.flatnonzero(available)))
            else:
                index=int(rng.choice(len(pool),p=weights/weights.sum()))
        selected.append(pool[index]); available[index]=False
        d=norm+norm[index]-2*(f@f[index])*(residual@residual[index])
        distance=np.minimum(distance,np.maximum(d,0))
    return np.asarray(selected,dtype=np.int64)


def acquire(method,features,pool,labeled,raw_p,student_p,teacher_p,support,dense,margin_min,rng,size=65):
    info={'exploration_count':0,'eligible_count':0,'pool_count':len(pool),'exploration_ids':[]}
    if method in ['random','combined','explore20']:
        selected=select_batch(method={'explore20':'explore'}.get(method,method),features=features,
                              pool=pool,labeled=labeled,probabilities=raw_p,size=size,rng=rng)
        if method=='explore20':
            info.update(exploration_count=13,exploration_ids=selected[-13:].tolist())
        return selected,info
    if method=='badge':
        return badge(features,pool,raw_p,size,rng),info
    q=teacher_p[pool]
    top=np.sort(q,axis=1)[:,-2:]
    margin=top[:,1]-top[:,0]
    divergence=js_divergence(student_p,q)
    eligible=(student_p.argmax(axis=1)!=q.argmax(axis=1)) & (divergence>=RULE['js_min']) & (margin>=margin_min)
    scores=divergence*margin
    if method in ['supported20','adaptive']:
        eligible &= (support[pool]>=RULE['support_min']) & dense[pool]
        scores *= support[pool]
    eligible_ids=pool[eligible]
    count=min(13,len(eligible_ids))
    if method=='adaptive':
        count=min(count,int(np.floor(size*min(RULE['max_exploration_fraction'],len(eligible_ids)/len(pool))+.5)))
    info.update(eligible_count=len(eligible_ids),exploration_count=count)
    # Choose the ordinary part first, then avoid it during semantic exploration.
    # Keep the ordinary candidate shortlist at 5*65 for every exploration quota,
    # matching the original explore20 rule; quota alone changes its batch size.
    ranking=np.lexsort((pool,-entropy(raw_p)))
    ordinary_candidates=pool[ranking[:min(5*size,len(pool))]]
    exploit=cover(features,ordinary_candidates,labeled,size-count,first=int(ordinary_candidates[0]))
    remaining=eligible & ~np.isin(pool,exploit)
    candidates=np.flatnonzero(remaining)
    candidates=candidates[np.lexsort((pool[candidates],-scores[candidates]))]
    candidates=pool[candidates[:max(count*5,count)]]
    count=min(count,len(candidates))
    exploration=cover(features,candidates,np.concatenate((labeled,exploit)),count) if count else np.array([],dtype=np.int64)
    selected=np.concatenate((exploit,exploration))
    if len(selected)<size:
        keep=~np.isin(pool,selected)
        fill=select_batch(method='combined',features=features,pool=pool[keep],labeled=np.concatenate((labeled,selected)),
                          probabilities=raw_p[keep],size=size-len(selected),rng=rng)
        selected=np.concatenate((selected,fill))
    info.update(exploration_count=count,exploration_ids=exploration.tolist(),
                mean_exploration_js=float(divergence[np.isin(pool,exploration)].mean()) if count else 0.)
    assert len(selected)==size and len(set(selected))==size and set(selected).issubset(pool)
    return selected,info
