"""Fold-local analyses using only held-out model outputs. No parameter fitting."""
import numpy as np

def compare(y, af, gaf, tau):
    """Per-fold additive counts and loss sums. Divide loss sums by total N after pooling."""
    y=np.asarray(y)
    assert af.shape == gaf.shape == (len(y),7)
    for p in (af,gaf):
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1)
    best=np.sort(af,axis=1)[:,-2:]
    use=best[:,1]-best[:,0]<=tau
    k=int(use.sum())
    # Retrospective comparison at exactly the same number of replacements.
    # The rank uses the entire held-out fold but never accesses y.
    matched=np.zeros(len(y),bool)
    matched[np.argsort(af.max(axis=1),kind='stable')[:k]]=True
    forecast=np.where(use[:,None],gaf,af)
    alternative=np.where(matched[:,None],gaf,af)
    original=af.argmax(axis=1)==y
    joint=gaf.argmax(axis=1)==y
    loss=lambda p:-np.log(p[np.arange(len(y)),y].clip(min=1e-15))
    change=loss(gaf)-loss(af)
    groups={}
    for tag,mask in [('use',use),('skip',~use)]:
        groups[tag]={}
        for key,state in [('both_correct',original&joint),('corrected',~original&joint),
                          ('damaged',original&~joint),('both_wrong',~original&~joint)]:
            groups[tag][key]=(int((state&mask).sum()),float(change[mask&state].sum()))
    assert np.isclose(sum(v[1] for g in groups.values() for v in g.values()),change.sum())
    assert np.isclose((loss(forecast)-loss(af)).sum(),change[use].sum())
    return groups,forecast,alternative, int((use!=matched).sum())

if __name__=='__main__':
    rng=np.random.default_rng(42)
    af,gaf=rng.dirichlet(np.ones(7),size=(2,100))
    y=rng.integers(7,size=len(af))
    for tau in (-1.,.15,.5,.8,1.):
        groups,p,q,num=compare(y,af,gaf,tau)
        assert sum(v[0] for g in groups.values() for v in g.values())==len(y)
        assert (p!=af).any(axis=1).sum()==(q!=af).any(axis=1).sum()
        _,p2,q2,_=compare((y+1)%7,af,gaf,tau)
        np.testing.assert_array_equal(p,p2)
        np.testing.assert_array_equal(q,q2)
    print('PASS conditional diagnostics')
