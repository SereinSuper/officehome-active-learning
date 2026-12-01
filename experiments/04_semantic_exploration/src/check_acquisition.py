"""Small numerical checks of gradient geometry and label-blind acquisition."""
import json
import numpy as np
from adaptive_strategies import acquire,softmax,badge,neighborhood
from strategies import select_batch

def main():
    rng=np.random.default_rng(71)
    f=rng.normal(size=(150,512)).astype(np.float32); f/=np.linalg.norm(f,axis=1,keepdims=True)
    p=softmax(rng.normal(size=(150,65)))
    r=p.copy(); r[np.arange(150),p.argmax(axis=1)]-=1
    a=np.column_stack((f,np.ones(150)))
    gradient=(r[:,:,None]*a[:,None,:]).reshape(150,-1)
    explicit=((gradient-gradient[4])**2).sum(axis=1)
    norm=(a*a).sum(axis=1)*(r*r).sum(axis=1)
    factored=norm+norm[4]-2*(a@a[4])*(r@r[4])
    assert np.allclose(explicit,factored,atol=1e-10)
    def reference_badge(seed):
        rg=np.random.default_rng(seed); used=np.zeros(150,dtype=bool); distance=np.full(150,np.inf); result=[]
        index=int(np.argmax((gradient*gradient).sum(axis=1)))
        for t in range(20):
            if t:
                weights=np.where(~used,distance,0); index=int(rg.choice(150,p=weights/weights.sum()))
            result.append(index); used[index]=True
            distance=np.minimum(distance,((gradient-gradient[index])**2).sum(axis=1))
        return result
    assert badge(f,np.arange(150),p,20,np.random.default_rng(8)).tolist()==reference_badge(8)
    pool=np.arange(130)
    support,dense,neighbors,density,cut=neighborhood(f,pool,p)
    assert set(neighbors.ravel()).issubset(pool)
    assert all(i not in neighbors[i] for i in range(130))
    chosen,info=acquire('adaptive',f,pool,np.array([],dtype=np.int64),p[pool],p[pool],p,support,dense,.1,np.random.default_rng(8))
    expected=select_batch('combined',f,pool,np.array([],dtype=np.int64),p[pool],65,np.random.default_rng(8))
    assert info['exploration_count']==0 and np.array_equal(chosen,expected)
    for method in ['disagreement20','supported20','adaptive']:
        q=np.roll(p,1,axis=1)
        chosen,info=acquire(method,f,pool,np.array([],dtype=np.int64),p[pool],p[pool],q,np.ones(150),np.ones(150,dtype=bool),0,np.random.default_rng(8))
        assert len(set(chosen))==65 and set(chosen).issubset(pool)
    print(json.dumps({'factorized_gradient_max_error':float(abs(explicit-factored).max()),'badge_reference_selection_exact':True,
        'zero_eligible_equals_combined':True,'neighbors_exclude_test_and_self':True,'unique_budget_valid':True}))

if __name__=='__main__': main()
