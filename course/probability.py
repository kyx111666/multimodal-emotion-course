"""Post-hoc comparison of probability rules with a common top label."""
import numpy as np

def alternatives(af, gaf, global_probs, tau):
    """No refitting or label input. Pass the threshold selected inside each fold."""
    assert tau in (.5,.8)
    assert af.shape==gaf.shape==global_probs.shape and af.shape[1]==7
    for p in (af,gaf,global_probs):
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1)
    top=np.sort(af,axis=1)[:,-2:]
    retain=(top[:,1]-top[:,0])>tau
    def select(p):
        return np.where(retain[:,None],p,gaf)
    original=select(af)
    uniform=select((2*af+1/7)/3)
    visual=select((2*af+global_probs)/3)
    for p in (uniform,visual):
        assert np.array_equal(original.argmax(1),p.argmax(1))
    return original,uniform,visual,retain

def paired_intervals(differences, group, fold, replicates=10000):
    """Rows are clips, columns are contrasts averaged across runs before resampling."""
    _,idx=np.unique(group,return_inverse=True)
    blocks=[np.unique(idx[fold==i]) for i in range(5)]
    size=len(np.unique(idx))
    assert sum(map(len,blocks))==size and replicates%100==0
    sums=np.zeros((size,differences.shape[1]+1))
    np.add.at(sums,idx,np.column_stack([differences,np.ones(len(idx))]))
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(replicates//100):
        counts=np.zeros((100,size))
        for ids in blocks:
            k=len(ids)
            offsets=rng.integers(k,size=(100,k))+np.arange(100)[:,None]*k
            counts[:,ids]=np.bincount(offsets.ravel(),minlength=100*k).reshape(100,k)
        totals=counts@sums
        draws.append(totals[:,:-1]/totals[:,[-1]])
    return np.quantile(np.vstack(draws),[.025,.975],axis=0)

if __name__=='__main__':
    af=np.array([[.75,.25],[.8,.2],[.95,.05],[.5,.5]])
    af=np.pad(af,((0,0),(0,5)))
    g=np.eye(7)[[1,1,1,1]]
    for tau,n in [(.5,2),(.8,1)]:
        p,u,v,k=alternatives(af,g,g,tau)
        assert k.sum()==n and np.array_equal(v[~k],g[~k])
        assert np.allclose(v[k],(2*af[k]+g[k])/3)
    assert np.allclose(paired_intervals(np.ones((20,2)),np.arange(20)//2,np.arange(20)//4,100),1)
    print('PASS label preservation and paired intervals')
