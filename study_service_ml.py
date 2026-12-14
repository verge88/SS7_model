"""Paired causal replay for one automatic route change. No live traffic."""
import json, csv, os, sys
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, RandomForestClassifier as RF
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import study_service as sim

OUT=Path('ml-results')
OUT.mkdir(exist_ok=True)
MODES=['threshold','logit','rf','hgb','hybrid']
CAPS=[128000,16000,11000,4000]
TRAIN=list(range(57101,57141))
CAL=list(range(57201,57221))
TEST=list(range(57301,57341))
assert len(set(TRAIN+CAL+TEST))==100
base_rule=sim.trigger
roles=['SP','SCP','STP']

def features(reports,t):
    # Current authenticated reports only; no timestamps, route, scenario or seed.
    blocks=[]
    for role in roles:
        nodes=[n for n in t.monitored if t.nodes[n].role==role]
        rows=[]
        for n in nodes:
            if n not in reports: continue
            c=reports[n]
            v=[sum(x for k,x in c.items() if k[0]==field) for field in
               ['begin','complete','timeout','drop','in','out','relay']]
            rows.append(v+[v[2]/max(1,v[1]+v[2]),(v[0]-v[1])/max(1,v[0])])
        a=np.array(rows or [[0]*9],dtype=float)
        blocks.append(np.r_[len(rows)/len(nodes),a.mean(0),a.max(0),a.std(0)])
    return np.array(blocks)

def collect(seed,cap,traffic):
    t=sim.Topology(seed)
    xx=[]; raw=[]
    def record(reports,ends):
        xx.append(features(reports,t))
        raw.append(base_rule(reports,ends))
        return False
    sim.trigger=record
    try: baseline=sim.run(seed,cap,'zonal',5,traffic)
    finally: sim.trigger=base_rule
    assert len(xx)==11
    return np.array(xx),np.array(raw),baseline

def sets(seeds):
    x=[];y=[]
    for i,seed in enumerate(seeds):
        # Balanced single scenario per world. No switching during fit.
        cap=CAPS[i%4]
        f,_,_=collect(seed,cap,sim.demand(sim.Topology(seed),seed))
        x.extend(f[:9])
        y.extend([0]*3+[0 if cap>=16000 else (1 if cap==11000 else 2)]*6)
    return np.array(x),np.array(y)

def flat(x): return x.reshape(len(x),-1)
def tree():return HGB(max_iter=50,max_leaf_nodes=7,min_samples_leaf=8,l2_regularization=1,random_state=17,early_stopping=False)
def train(x,y):
    # Labels describe imposed capacity classes; not individual malicious nodes.
    return dict(logit=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(flat(x),y),
       rf=RF(n_estimators=100,min_samples_leaf=3,random_state=17,n_jobs=1).fit(flat(x),y),
       hgb=tree().fit(flat(x),y),
       role=[tree().fit(x[:,j,:],y>0) for j in range(len(roles))])

def scores(x,model):
    s={m:1-model[m].predict_proba(flat(x))[:,0:1] for m in ['logit','rf','hgb']}
    s['hybrid']=np.column_stack([s['hgb']]+[h.predict_proba(x[:,j,:])[:,1] for j,h in enumerate(model['role'])])
    return s

def calibrate(x,y,model):
    cuts={}
    for m,s in scores(x,model).items():
        v=s.max(axis=1)
        # no raw false hits on calibration normal windows; strict threshold
        cuts[m]=float(v[y==0].max())
    return cuts

def first(hit,k):
    for i in range(k-1,len(hit)):
        if hit[i-k+1:i+1].all(axis=0).any():return i
    return -1

def replay(seed,cap,traffic,at,xx):
    step=-1
    t=sim.Topology(seed)
    def fire(reports,ends):
        nonlocal step
        step+=1
        assert np.array_equal(features(reports,t),xx[step])
        return step==at
    sim.trigger=fire
    try:r=sim.run(seed,cap,'zonal',5,traffic)
    finally:sim.trigger=base_rule
    assert r['alert_any']==1
    return r

def test(models,cuts):
    runs=[]; observations=[]
    for seed in TEST:
        traffic=sim.demand(sim.Topology(seed),seed)
        for cap in CAPS:
            xx,raw,baseline=collect(seed,cap,traffic)
            empty=sim.run(seed,cap,'none',0,traffic)
            cache={-1:baseline}
            s=scores(xx,models)
            for i in range(11):
                observations.append(dict(seed=seed,capacity=cap,epoch=i,threshold=int(raw[i]),
                    **{m:float(v[i].max()) for m,v in s.items()},
                    **{role:float(s['hybrid'][i,j+1]) for j,role in enumerate(roles)}))
            for k in (1,3):
                for m in ['none','poll_only']+MODES:
                    at=-1
                    if m in MODES:
                        hit=raw[:,None] if m=='threshold' else s[m]>cuts[m]
                        at=first(hit,k)
                    if at not in cache:cache[at]=replay(seed,cap,traffic,at,xx)
                    r=empty if m=='none' else cache[at]
                    runs.append(dict(r,mode=m,persistence=k,first_epoch=at,
                        pre=int(0<=at<3),on_time=int(3<=at<=8)))
        print('TEST',seed,flush=True)
    return runs,observations

def write(name,data):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

def summary(rows):
    by={(r['seed'],r['capacity'],r['mode'],r['persistence']):r for r in rows}
    assert len(rows)==len(by)==2240
    rng=np.random.default_rng(42)
    res=[]
    for cap in CAPS:
        for k in (1,3):
            for m in ['none','poll_only']+MODES:
                group=[by[i,cap,m,k] for i in TEST]
                a=dict(capacity=cap,persistence=k,mode=m,worlds=len(TEST))
                for field in ['Q_pct','K95_pct','lost','below95_s','alarm_s','switch_s','kie_hop_bytes']:
                    vals=[r[field] for r in group if r[field] is not None]
                    a[field]=float(np.mean(vals)) if vals else None
                for field in ['alert_any','pre','on_time']:a[field]=sum(r[field] for r in group)
                for other in ['none','poll_only','threshold','hgb','rf']:
                    diff=np.array([r['Q_pct']-by[r['seed'],cap,other,k]['Q_pct'] for r in group])
                    key='delta_vs_'+other
                    a[key]=diff.mean()
                    a[key+'_lo'],a[key+'_hi']=np.percentile(rng.choice(diff,(5000,len(diff))).mean(axis=1),[2.5,97.5])
                res.append(a)
    return res

if __name__=='__main__':
    assert first(np.array([[1,0],[0,1],[1,0]],bool),3)==-1
    assert first(np.ones((3,1),bool),3)==2
    x,y=sets(TRAIN)
    models=train(x,y)
    xc,yc=sets(CAL)
    cuts=calibrate(xc,yc,models)
    print(cuts,flush=True)
    meta=dict(train=TRAIN,cal=CAL,test=TEST,cuts=cuts,commit=os.getenv("GITHUB_SHA"),numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version)
    (OUT/'meta.json').write_text(json.dumps(meta,indent=2))
    rows,obs=test(models,cuts)
    write('runs.csv',rows)
    write('scores.csv',obs)
    write('summary.csv',summary(rows))
