"""World-separated hard-example mining for the extreme-FPR tail."""
import numpy as np
from sklearn.metrics import roc_curve
from . import degradation_evidence as V9

TARGET=.0003

def tail_weights(seed,y,score,base,norm_count):
    w=base.copy()
    for k in np.unique(seed):
        n=(seed==k)&~y;pos=(seed==k)&y
        assert n.any() and pos.any()
        count=max(1,int(np.ceil(TARGET*norm_count[int(k)])))
        t=V9.allowed_cut(score[n],min(count,int(n.sum())))
        broad=V9.allowed_cut(score[n],min(5*count,int(n.sum())))
        w[n]*=1+8*(score[n]>broad)+12*(score[n]>t)
        w[pos]*=1+5*(score[pos]<=t)+2*(score[pos]<=broad)
        for mask in (n,pos):
            w[mask]*=base[mask].sum()/w[mask].sum()
    return w

def partial_auc(y,score,alpha):
    assert 0<alpha<=1
    f,t,_=roc_curve(y,score,drop_intermediate=False)
    j=int(np.searchsorted(f,alpha,side="right"))
    ff=f[:j];tt=t[:j]
    if ff[-1]<alpha:
        ff=np.r_[ff,alpha];tt=np.r_[tt,np.interp(alpha,f,t)]
    return float(np.sum(np.diff(ff)*(tt[1:]+tt[:-1])/2)/alpha)

def tail_summary(seed,y,score,norm_count):
    out=[]
    for k in np.unique(seed):
        ix=seed==k;normal=int((ix&~y).sum())
        a=min(1.,TARGET*norm_count[int(k)]/normal)
        out.append(dict(seed=int(k),alpha=a,pauc=partial_auc(y[ix],score[ix],a)))
    return dict(mean=float(np.mean([v["pauc"] for v in out])),worlds=out)

def folds_for(seed,dev):
    return np.array([((i%6)+i//6)%3 for i in [dev.index(int(k)) for k in np.unique(seed)]],int)

def nested_mining(q,y,seed,base,norm_count,it,dev,estimator):
    unique=np.unique(seed);f=folds_for(seed,dev)
    fold=f[np.searchsorted(unique,seed)]
    first=np.full(len(y),np.nan);second=first.copy()
    for hold in range(3):
        test=fold==hold;train=~test
        assert not set(seed[train])&set(seed[test])
        m=estimator(it).fit(q[train],y[train],sample_weight=base[train])
        first[test]=m.predict_proba(q[test])[:,1];del m
        inner=np.full(len(y),np.nan)
        for h in range(3):
            if h==hold:continue
            tr=train&(fold!=h);va=train&(fold==h)
            m=estimator(it).fit(q[tr],y[tr],sample_weight=base[tr])
            inner[va]=m.predict_proba(q[va])[:,1];del m
        assert np.isfinite(inner[train]).all()
        w=tail_weights(seed[train],y[train],inner[train],base[train],norm_count)
        m=estimator(it).fit(q[train],y[train],sample_weight=w)
        second[test]=m.predict_proba(q[test])[:,1];del m
        print("V37_FOLD",hold,int(test.sum()),flush=True)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    return first,second
