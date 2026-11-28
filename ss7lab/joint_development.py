"""v0.14: jointly constrained calibration without per-head quotas.

Use actual union of raw alerts and same-node cooldown notifications.
Sparse search is checked against the original full operational evaluator.
No model retraining, no modification of scenarios or KIE.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from . import detectors as D
from . import temporal_development as T
from . import normalized_development as N
from . import tail_development as V
from . import sequential_development as S
from . import episode_development as E
from . import forecast_development as F
from . import hybrid_development as H
from .simulator import CLASSES

CAL=tuple(range(44101,44109))
TEST=tuple(range(44201,44209))
assert len(set(CAL+TEST))==16
assert not set(CAL+TEST)&set(F.TRAIN+F.CAL+F.TEST+N.TRAIN+N.CAL+N.TEST)
HEADS=N.HEADS
RAW_CAL=16.
NOTICE_CAL=2.
MIN_CLASS=.70
MAX_GRID=64

class World:
    def __init__(self,d,p,raw,notice):
        self.d=d;self.p=p
        self.ids=d.episode.to_numpy();self.nodes=d.nid.to_numpy();self.times=d.t.to_numpy()
        self.normal=self.ids<0
        self.raw_cap=math.floor(raw*D.duration(d)+1e-10)
        self.notice_cap=math.floor(notice*D.duration(d)+1e-10)
        self.day=D.duration(d)
        ep=d[d.episode>=0].groupby("episode",sort=True).first()
        self.eids=ep.index.to_numpy()
        self.classes=np.asarray([CLASSES.index(x) for x in ep.attack],int)
        self.truth=(ep.attack.eq("compromise")&ep["mode"].eq("truthful")).to_numpy()
        self.eindex={int(e):i for i,e in enumerate(self.eids)}
        self.confirm={h:D.confirmation(d,x) for h,x in p.items()}
        self.good=np.full(len(d),-1,int)
        for i in range(D.PERSIST-1,len(d)):
            e=int(self.ids[i])
            if e>=0 and np.all(self.ids[i-D.PERSIST+1:i+1]==e):
                self.good[i]=self.eindex[e]
    def entry(self,h,v):
        x=self.p[h]
        raw=np.flatnonzero(self.normal&(x>v))
        confirmed=np.flatnonzero(self.confirm[h]>v)
        return raw,confirmed
    def evaluate(self,entries,force=False):
        raw=np.unique(np.concatenate([x[0] for x in entries]))
        if len(raw)>self.raw_cap and not force:return None
        ends=np.unique(np.concatenate([x[1] for x in entries]))
        last={};hits=np.zeros(len(self.eids),bool);false=0
        for i in ends:
            n=int(self.nodes[i]);t=int(self.times[i])
            if t-last.get(n,-100000)<D.COOLDOWN:continue
            last[n]=t;j=self.good[i]
            if j<0:
                false+=1
                if false>self.notice_cap and not force:return None
            else:hits[j]=True
        return hits,len(raw),false

def grid(worlds,h,anchors):
    # Any feasible joint solution must satisfy the complete raw budget
    # for each individual head. Hence no threshold below low is necessary.
    low=max(D.cut(w.p[h][w.normal],RAW_CAL,w.day) for w in worlds)
    high=max(float(np.max(w.p[h])) for w in worlds)
    values={low,high}
    for w in worlds:
        x=w.p[h][w.normal]
        values.update(float(v) for v in x[x>=low])
        # Include episode-level confirmation boundaries and mixed/normal
        # confirmation values. Strict comparison uses nextafter below.
        z=w.confirm[h]
        for j in range(len(w.eids)):
            q=z[w.good==j];q=q[np.isfinite(q)]
            if len(q):
                v=float(np.nextafter(q.max(),-np.inf))
                if low<=v<=high:values.add(v)
        q=z[(w.good<0)&np.isfinite(z)&(z>=low)]
        values.update(map(float,q))
    fixed={low,high}|{float(a[h]) for a in anchors if h in a and low<=a[h]<=high}
    v=np.asarray(sorted(values|fixed),float)
    if len(v)>MAX_GRID:
        ix=np.unique(np.linspace(0,len(v)-1,MAX_GRID,dtype=int))
        v=np.asarray(sorted(set(v[ix])|fixed),float)
    return v

def quality(r):
    # Avoid a class being effectively disabled, subject to the same global
    # budgets. Above the prespecified floor, optimize total recall.
    return (min(r["worst"],MIN_CLASS),r["recall"],r["macro"],r["truthful"],
            -r["worst_raw"],-r["worst_notice"],-r["total_raw"])

class Search:
    def __init__(self,frames,ps,anchors):
        self.heads=list(ps[0]);assert all(list(p)==self.heads for p in ps)
        self.worlds=[World(d,p,RAW_CAL,NOTICE_CAL) for d,p in zip(frames,ps)]
        self.grids=[grid(self.worlds,h,anchors) for h in self.heads]
        self.entries=[[ [w.entry(h,v) for w in self.worlds] for v in g]
                      for h,g in zip(self.heads,self.grids)]
        self.classes=np.concatenate([w.classes for w in self.worlds])
        self.truth=np.concatenate([w.truth for w in self.worlds])
        self.class_count=np.bincount(self.classes,minlength=len(CLASSES))
        self.cache={};self.log=[]
    def cuts(self,ix):return dict(zip(self.heads,[float(g[i]) for g,i in zip(self.grids,ix)]))
    def indices(self,c):
        return tuple(int(np.argmin(np.abs(g-float(c[h])))) for h,g in zip(self.heads,self.grids))
    def evaluate(self,ix):
        ix=tuple(ix)
        if ix in self.cache:return self.cache[ix]
        hits=[];raw=[];notice=[]
        for j,w in enumerate(self.worlds):
            e=[self.entries[k][i][j] for k,i in enumerate(ix)]
            q=w.evaluate(e)
            if q is None:self.cache[ix]=None;return None
            a,b,c=q;hits.append(a);raw.append(b/w.day);notice.append(c/w.day)
        hits=np.concatenate(hits)
        by=np.bincount(self.classes,weights=hits.astype(float),minlength=len(CLASSES))/self.class_count
        result=dict(recall=float(hits.mean()),macro=float(by.mean()),worst=float(by.min()),
                    truthful=float(hits[self.truth].mean()),worst_raw=float(max(raw)),
                    worst_notice=float(max(notice)),total_raw=float(sum(raw)),feasible=True,
                    by_attack=dict(zip(CLASSES,map(float,by))))
        self.cache[ix]=result;return result
    def optimize(self,anchors):
        off=tuple(len(g)-1 for g in self.grids)
        seeds=[off]
        for c in anchors:
            ix=self.indices(c)
            if self.evaluate(ix) is not None and ix not in seeds:seeds.append(ix)
        # Multiple deterministic starts and head orderings. Coordinate
        # changes may raise or lower thresholds; never accept infeasible.
        orders=[list(range(len(off))),list(reversed(range(len(off))))]
        if "location_tracking" in self.heads:
            loc=self.heads.index("location_tracking")
            orders.append([loc]+[i for i in range(len(off)) if i!=loc])
        best=None
        for si,start in enumerate(seeds):
            for oi,order in enumerate(orders if si==0 else orders[:1]):
                ix=start;r=self.evaluate(ix);assert r is not None
                for passno in range(2):
                    before=ix
                    for k in order:
                        bi=ix;br=r
                        for j in range(len(self.grids[k])):
                            if j==ix[k]:continue
                            cand=list(ix);cand[k]=j;cand=tuple(cand)
                            rr=self.evaluate(cand)
                            if rr is not None and quality(rr)>quality(br):bi,br=cand,rr
                        ix,r=bi,br
                    self.log.append(dict(start=si,order=oi,passno=passno,cuts=self.cuts(ix),**r))
                    if ix==before:break
                if best is None or quality(r)>quality(best[1]):best=(ix,r)
        cuts=self.cuts(best[0]);result=best[1]
        print("JOINT_SEARCH",len(self.cache),[len(g) for g in self.grids],result,flush=True)
        return cuts,result

def choose(frames,ps,anchors):
    search=Search(frames,ps,anchors);cuts,r=search.optimize(anchors)
    assert D.feasible(frames,ps,cuts,RAW_CAL,NOTICE_CAL)
    exact=S.result(frames,ps,cuts,"joint")
    for k in ("recall","macro","worst","truthful","worst_raw","worst_notice"):
        assert np.isclose(exact[k],r[k]),(k,exact[k],r[k])
    return cuts,r,search.log

def scores(p):
    old={h:p["frozen:"+h] for h in HEADS}
    return old

def run_cal(root,seeds,prior,prior11,out):
    saved=json.loads((prior/"selection.json").read_text())["cuts"]
    v11=json.loads((prior11/"selection.json").read_text())["cuts"]
    cal=[V.read(root,s) for s in seeds]
    frames=[d for d,p in cal];ps=[scores(p) for d,p in cal];del cal
    frozen=saved["selected"];old11=v11["selected"]
    legacy,lr,log=E.choose(frames,ps,"legacy_recal")
    a,b=E.RAW_CAL,E.NOTICE_CAL
    try:
        E.RAW_CAL,E.NOTICE_CAL=RAW_CAL,NOTICE_CAL
        matched,mr,mlog=E.choose(frames,ps,"legacy_matched")
    finally:E.RAW_CAL,E.NOTICE_CAL=a,b
    cuts={"normalized_frozen":frozen,"v11_frozen":old11,"legacy_recal":legacy,"legacy_matched":matched}
    anchors=[frozen,old11,legacy,matched]
    c,rr,search=choose(frames,ps,anchors);cuts["joint"]=c
    local=[{"all":V.read(root,s)[1]["local"]} for s in seeds]
    lc,_,ll=E.choose(frames,local,"local_recal")
    cuts["local_recal"]=lc;cuts["local_frozen"]=saved["local_extended"]
    # Fixed frozen fallbacks may be selected only if they meet the same
    # calibration reserve. Include all feasible policies in the comparison.
    results={}
    for name,q in cuts.items():
        pp=local if name.startswith("local_") else ps
        res=S.result(frames,pp,q,name)
        res["reserve_ok"]=D.feasible(frames,pp,q,RAW_CAL,NOTICE_CAL)
        res["total_raw"]=sum(len(D.budget_counts(d,p,q)[0])/D.duration(d) for d,p in zip(frames,pp))
        results[name]=res
        print("CAL_VARIANT",name,res,flush=True)
    candidates=[n for n in ("joint","legacy_matched","legacy_recal","normalized_frozen","v11_frozen") if results[n]["reserve_ok"]]
    selected=max(candidates,key=lambda n:quality(results[n]))
    cuts["selected"]=cuts[selected]
    pd.DataFrame([dict(model=n,**q) for n,q in results.items()]).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(cal=list(seeds),selected=selected,cuts=cuts,raw_cal=RAW_CAL,
        notice_cal=NOTICE_CAL,min_class=MIN_CLASS,legacy_search=log,matched_search=mlog,joint_search=search,local_search=ll),indent=2))
    print("SELECTED",selected,results[selected],flush=True)
    return cuts,selected

def evaluate(root,prior,prior11,out):
    cuts,selected=run_cal(root,CAL,prior,prior11,out)
    rows=[];eps=[];alerts=[];diag=[];trans=[]
    for seed in TEST:
        d,p=V.read(root,seed);base=scores(p);local={"all":p["local"]}
        tr=json.loads((root/f"score-{seed}"/"transport.json").read_text())
        trans.append({k:v for k,v in tr.items() if k not in ("audit","adjacency")})
        for n,c in cuts.items():
            pp=local if n.startswith("local_") else base
            m,e,a=T.measure(d,pp,c,n,seed);m["profile"]=tr["profile"]
            for x in e:x["profile"]=tr["profile"]
            rows.append(m);eps.extend(e);alerts.extend(a);diag.extend(E.diagnostics(d,pp,c,e,n,seed))
            print("TEST",seed,n,m["recall"],m["raw_day"],m["notice_day"],flush=True)
    m=pd.DataFrame(rows);e=pd.DataFrame(eps);dg=pd.DataFrame(diag)
    summary=m.groupby("model").agg(worlds=("seed","count"),detected=("detected","sum"),episodes=("episodes","sum"),
         recall=("recall","mean"),fpr=("fpr","mean"),raw_day=("raw_day","mean"),worst_raw=("raw_day","max"),
         notice_day=("notice_day","mean"),worst_notice=("notice_day","max"),budgets=("budget_ok","sum")).reset_index()
    by=e.groupby(["model","attack"]).agg(episodes=("episode","count"),detected=("detected","sum"),recall=("detected","mean"),
        typed_recall=("typed","mean"),delay=("delay_s","median")).reset_index()
    summary=summary.merge(by.groupby("model").recall.agg(macro_recall="mean",worst_class="min").reset_index(),on="model")
    comp=e[e.attack=="compromise"].groupby(["model","mode"]).detected.agg(["count","sum","mean"]).reset_index()
    why=dg[(dg.attack=="compromise")&(dg["mode"]=="truthful")].groupby(["model","reason"]).size().unstack(fill_value=0).reset_index()
    pairs=[H.paired(e,"joint","legacy_matched"),H.paired(e,"joint","legacy_recal")]+[H.paired(e,"selected",b) for b in ("local_recal","normalized_frozen","v11_frozen")]
    last=0.
    for i,x in enumerate(sorted(pairs,key=lambda x:x["p_raw"])):
        last=max(last,min(1.,(len(pairs)-i)*x["p_raw"]));x["p_holm"]=last
    trans=pd.DataFrame(trans);trans["kie_delivery"]=trans.received/trans.polls
    for n,q in (("summary",summary),("metrics",m),("episodes",e),("by_attack",by),("compromise",comp),
                ("alerts",pd.DataFrame(alerts)),("diagnostics",dg),("truthful_misses",why),
                ("paired",pd.DataFrame(pairs)),("transport",trans)):
        q.to_csv(out/(n+".csv"),index=False)
    print("SUMMARY\n",summary.to_string(index=False),"\nBY ATTACK\n",by.to_string(index=False),
          "\nCOMPROMISE\n",comp.to_string(index=False),"\nTRUTHFUL_MISSES\n",why.to_string(index=False),
          "\nPAIRED\n",pd.DataFrame(pairs).to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("score","evaluate","replay-cal"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int)
    for n in ("frozen","models","prior","prior11"):p.add_argument("--"+n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=="score":V.save_scores(a.root,a.seed,a.frozen,a.models,a.prior,a.output)
    elif a.mode=="replay-cal":run_cal(a.root,F.CAL,a.prior,a.prior11,a.output)
    else:evaluate(a.root,a.prior,a.prior11,a.output)
if __name__=="__main__":main()
