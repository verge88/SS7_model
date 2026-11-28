"""v0.34 expanded independent training and calibration, staged execution.
Offline synthetic observations only. All thresholds are CAL-only.
"""
import argparse,json,time
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,IsolationForest,HistGradientBoostingClassifier
from sklearn.svm import OneClassSVM
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,precision_recall_curve,f1_score,precision_score
from . import ml_baseline_benchmark as B
from . import hybrid_cascade_benchmark as C
from . import irsf_development as Q
from . import normalized_development as N
from . import detectors as D
from . import joint_development as J
from . import rolecut_development as R
from . import temporal_development as T

RUNS=tuple(range(1,11))
TRAIN_PHASES=tuple(f"train_{i}" for i in range(1,9))
CAL_PHASES=tuple(f"cal_{i}" for i in range(1,9))
PHASES=TRAIN_PHASES+("stack",)+CAL_PHASES+("test",)
GROUPS=("neural","classic","hgb")
NAMES=("Isolation Forest","One-Class SVM","Autoencoder","VAE","LSTM-AE","Temporal-Attention-AE",
       "Random Forest","Gradient Boosting","Cascade","Meta-Ensemble","Hybrid HGB-KIE")
CONTROLS=("HGB + KIE","Cascade-Stage1","Cascade-Stage2","HGB (no processor)","HGB (no peer)")
ALL=NAMES+CONTROLS
NEURAL=NAMES[2:6]
PROFILES=("moderate","busy","peak")
ATTACK_MAP=dict(sms_interception="sms_intercept",location_tracking="location_track",
                signalling_dos="signaling_dos",irsf="irsf",compromise="slave_compromise")
L=10
EPOCHS=12
RAW_CAL=12.
NOTICE_CAL=1.5

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 65000+100*PHASES.index(phase)+run

def profile_for(run,phase):
    i=(run-1)%3
    return PROFILES[(i+PHASES.index(phase))%3] if phase in TRAIN_PHASES or phase in CAL_PHASES else PROFILES[i]

def load(root,run,phase):
    s=seed_for(run,phase)
    d=Q.load(root,s);c=B.full_columns(d)
    m=d[N.META].copy();m["kie_received"]=d.kie_received.to_numpy();m["kie_age"]=d.kie_age.to_numpy()
    x=B.array(d,c)
    assert m.seed.nunique()==1 and int(m.seed.iloc[0])==s
    return m,x,c

def labels(d):
    return np.array([B.LABELS.index(a) if e>=0 else 0 for a,e in zip(d.attack,d.episode)],int)

def sample(d,seed,normal=5000):
    y=labels(d);p=np.flatnonzero(y>0);n=np.flatnonzero(y==0)
    ix=np.union1d(p,np.random.default_rng(seed).choice(n,min(normal,len(n)),replace=False))
    z=y[ix];q=d.iloc[ix];w=np.ones(len(ix))
    cnt=q.loc[z>0,"episode"].value_counts()
    w[z>0]=1/q.loc[z>0,"episode"].map(cnt).to_numpy()
    for k in range(len(B.LABELS)):
        assert (z==k).any()
        w[z==k]*=len(w)/(len(B.LABELS)*w[z==k].sum())
    return ix,z,w

def lag_indices(d):
    g=D.groups(d).to_numpy();ix=np.arange(len(d))
    a=np.maximum(ix[:,None]-np.arange(L-1,-1,-1)[None,:],0)
    for j in range(L-2,-1,-1):
        bad=g[a[:,j]]!=g[ix];a[bad,j]=a[bad,j+1]
    return a

class DenseAE(nn.Module):
    def __init__(self,d,vae=False):
        super().__init__();self.vae=vae
        self.enc=nn.Sequential(nn.Linear(d,48),nn.ReLU())
        self.mu=nn.Linear(48,12);self.lv=nn.Linear(48,12)
        self.dec=nn.Sequential(nn.Linear(12,48),nn.ReLU(),nn.Linear(48,d))
    def forward(self,x):
        h=self.enc(x);mu=self.mu(h)
        if not self.vae:return self.dec(mu),torch.zeros(len(x),device=x.device)
        lv=self.lv(h).clamp(-8,8)
        z=mu+torch.randn_like(mu)*(lv*.5).exp() if self.training else mu
        kl=-.5*(1+lv-mu.square()-lv.exp()).mean(1)
        return self.dec(z),kl

class SeqAE(nn.Module):
    def __init__(self,d,attn=False):
        super().__init__();self.attn=attn
        self.enc=nn.LSTM(d,32,batch_first=True)
        self.att=nn.Linear(32,1)
        self.dec=nn.LSTM(32,32,batch_first=True)
        self.out=nn.Linear(32,d)
    def forward(self,x):
        h,(hn,_)=self.enc(x)
        ctx=(h*torch.softmax(self.att(h),dim=1)).sum(1) if self.attn else hn[-1]
        z=self.dec(ctx.unsqueeze(1).expand(-1,x.shape[1],-1))[0]
        return self.out(z),torch.zeros(len(x),device=x.device)

def neural_loss(model,x):
    z,kl=model(x)
    return (z-x).square().flatten(1).mean(1)+.1*kl

def fit_neural(name,normal,seq,seed):
    torch.manual_seed(seed)
    temporal=name in NEURAL[2:]
    x=torch.from_numpy(seq if temporal else normal)
    net=SeqAE(x.shape[-1],name==NEURAL[3]) if temporal else DenseAE(x.shape[-1],name=="VAE")
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    g=torch.Generator().manual_seed(seed);hist=[]
    for epoch in range(EPOCHS):
        net.train();total=0.
        for ix in torch.randperm(len(x),generator=g).split(128 if temporal else 256):
            opt.zero_grad();loss=neural_loss(net,x[ix]).mean();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=float(loss.detach())*len(ix)
        hist.append(total/len(x))
    return net.eval(),hist

def neural_predict(model,name,x,lag):
    out=[]
    with torch.no_grad():
        for i in range(0,len(x),512):
            a=x[lag[i:i+512]] if name in NEURAL[2:] else x[i:i+512]
            out.append(neural_loss(model,torch.from_numpy(a)).numpy())
    return np.concatenate(out).astype(float)

def rf(seed):
    return RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=10,n_jobs=2,random_state=seed)

def gb(seed):
    return GradientBoostingClassifier(n_estimators=70,max_depth=2,max_features="sqrt",learning_rate=.08,random_state=seed)

def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=40,
        l2_regularization=9,learning_rate=.07,early_stopping=False,random_state=seed)

def fit_est(model,x,y,w):
    return model.fit(x,y,sample_weight=C.balance(y,w))

def prepare(root,run,out):
    train=[];cols=None;seq_raw=[]
    for phase in TRAIN_PHASES:
        d,x,c=load(root,run,phase)
        if cols is None:cols=c
        assert c==cols
        ix,y,w=sample(d,seed_for(run,phase),normal=2500)
        lag=lag_indices(d);eligible=np.flatnonzero((d.episode.to_numpy()[lag]<0).all(1))
        rng=np.random.default_rng(seed_for(run,phase))
        ends=rng.choice(eligible,min(900,len(eligible)),replace=False)
        seq_raw.append(x[lag[ends]])
        train.append((x[ix],y,w))
        del d,x,lag
    x=np.concatenate([a[0] for a in train]);y=np.concatenate([a[1] for a in train]);w=np.concatenate([a[2] for a in train]);del train
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    im_normal=SimpleImputer(strategy="median",keep_empty_features=True).fit(x[y==0])
    xn=im_normal.transform(x[y==0]).astype(np.float32,copy=False)
    x=im.transform(x).astype(np.float32,copy=False)
    sc=StandardScaler().fit(xn)
    def scale(a):return sc.transform(a).clip(-20,20).astype(np.float32,copy=False)
    normal=scale(xn);seq=np.concatenate(seq_raw);del seq_raw
    seq=scale(im_normal.transform(seq.reshape(-1,len(cols)))).reshape(-1,L,len(cols))
    # Each preparation artifact belongs to exactly one repetition.
    joblib.dump(dict(cols=cols,im=im,im_normal=im_normal,sc=sc),out/"preprocess.joblib",compress=2)
    np.savez_compressed(out/"train.npz",x=x,y=y,w=w,xn=xn,normal=normal,seq=seq)
    print("TRAIN",run,len(y),len(cols),np.bincount(y),flush=True)

def fit_group(root,run,group,out):
    base=joblib.load(root/"preprocess.joblib");cols=base["cols"]
    with np.load(root/"train.npz",allow_pickle=False) as a:
        x=a["x"];y=a["y"];w=a["w"]
        if group=="neural":xn=a["xn"];normal=a["normal"];seq=a["seq"]
    seed=68000+run;torch.set_num_threads(2)
    binary=(y>0).astype(int);comp=(y==B.LABELS.index("compromise")).astype(int)
    est={};hist={};si=[cols.index(k) for k in C.article_subset(cols)];ki=[cols.index(k) for k in C.specialist(cols)]
    if group=="neural":
        est["Isolation Forest"]=IsolationForest(n_estimators=120,max_samples=512,n_jobs=2,random_state=seed).fit(xn)
        rng=np.random.default_rng(seed)
        ix=rng.choice(len(normal),min(1600,len(normal)),replace=False)
        est["One-Class SVM"]=OneClassSVM(kernel="rbf",gamma="scale",nu=.05,cache_size=512).fit(normal[ix])
        for name in NEURAL:est[name],hist[name]=fit_neural(name,normal,seq,seed+NEURAL.index(name))
    elif group=="classic":
        est["Random Forest"]=fit_est(rf(seed),x,binary,w)
        est["Gradient Boosting"]=fit_est(gb(seed),x,binary,w)
        sub=C.article_subset(cols);si=[cols.index(k) for k in sub]
        est["cascade_gb"]=fit_est(gb(seed+1),x[:,si],comp,w)
        est["cascade_rf"]=fit_est(rf(seed+1),x[:,si],comp,w)
    elif group=="hgb":
        est["HGB + KIE"]=fit_est(hgb(seed),x,y,w)
        sk=C.specialist(cols);ki=[cols.index(k) for k in sk]
        for role in R.ROLES:
            ix=np.flatnonzero(x[:,cols.index("role_"+role)]==1)
            assert len(np.unique(comp[ix]))==2
            est["role_"+role]=fit_est(hgb(seed+1),x[ix][:,ki],comp[ix],w[ix])
        for name,keep in (("HGB (no processor)",C.no_proc(cols)),("HGB (no peer)",B.columns_for(cols,"hgb_report_only"))):
            # Fit each ablated model on exactly the common sampled rows.
            est[name]=fit_est(hgb(seed),x[:,[cols.index(k) for k in keep]],y,w)
    else:raise ValueError(group)
    joblib.dump(dict(**base,est=est,si=si,ki=ki,hist=hist),out/"models.joblib",compress=2)
    if group=="classic":
        pd.DataFrame(dict(feature=cols,importance=est["Random Forest"].feature_importances_)).to_csv(out/"importance.csv",index=False)
    if group=="neural":
        pd.DataFrame(hist).rename_axis("epoch").to_csv(out/"training.csv")
    print("FIT",run,group,len(y),flush=True)

def predict_world(d,x,b):
    e=b["est"];c=b["cols"];xn=b["im_normal"].transform(x).astype(np.float32,copy=False)
    x=b["im"].transform(x).astype(np.float32,copy=False)
    z=b["sc"].transform(xn).clip(-20,20).astype(np.float32,copy=False)
    lag=lag_indices(d);scores={}
    def one(name,s):scores[name]={"all":np.asarray(s,float)}
    def prob(m,a):
        return np.concatenate([m.predict_proba(a[i:i+4096]) for i in range(0,len(a),4096)])
    def multi(name,p):
        assert p.shape[1]==len(B.LABELS)
        scores[name]={h:p[:,i].astype(float) for i,h in enumerate(B.LABELS) if i}
    one("Isolation Forest",-e["Isolation Forest"].decision_function(xn))
    one("One-Class SVM",-np.concatenate([e["One-Class SVM"].decision_function(z[i:i+2048]) for i in range(0,len(z),2048)]))
    for name in NEURAL:one(name,neural_predict(e[name],name,z,lag))
    for name in ("Random Forest","Gradient Boosting"):one(name,prob(e[name],x)[:,1])
    s1=scores["Random Forest"]["all"]
    s2=.5*(prob(e["cascade_gb"],x[:,b["si"]])[:,1]+prob(e["cascade_rf"],x[:,b["si"]])[:,1])
    one("Cascade-Stage1",s1);scores["Cascade-Stage2"]={"compromise":s2.astype(float)}
    scores["Cascade"]={"all":s1,"compromise":s2.astype(float)}
    multi("HGB + KIE",prob(e["HGB + KIE"],x))
    p=np.zeros(len(d));fresh=d.kie_received.eq(1).to_numpy()&d.kie_age.eq(0).to_numpy()
    for role in R.ROLES:
        ix=np.flatnonzero(d.role.eq(role).to_numpy()&fresh)
        if len(ix):p[ix]=prob(e["role_"+role],x[ix][:,b["ki"]])[:,1]
    scores["Hybrid HGB-KIE"]=dict(scores["HGB + KIE"],compromise_behavior=p)
    for name,keep in (("HGB (no processor)",C.no_proc(c)),("HGB (no peer)",B.columns_for(c,"hgb_report_only"))):
        multi(name,prob(e[name],x[:,[c.index(k) for k in keep]]))
    assert all(np.isfinite(v).all() for p in scores.values() for v in p.values())
    return scores

def stack_matrix(p):
    return np.column_stack([p[n]["all"] for n in NAMES[:8]])

def operational(d,p,c,name):
    if name=="Hybrid HGB-KIE":
        R.exact_equivalence(d,p,c,("compromise_behavior",))
        return R.collapse(d,p,c,("compromise_behavior",))
    return p,c

def calibrate(frames,ps,name,base=None):
    J.RAW_CAL,J.NOTICE_CAL,J.MIN_CLASS=RAW_CAL,NOTICE_CAL,.90
    if name=="Hybrid HGB-KIE":
        pp=[R.expand(d,p,("compromise_behavior",)) for d,p in zip(frames,ps)]
        anchor=dict(base)
        for k in pp[0]:
            if k not in anchor:anchor[k]=max(float(np.max(p[k])) for p in pp)
        c,_,_=J.choose(frames,pp,[anchor])
    elif name=="Cascade":
        anchor={"all":base["all"],"compromise":max(float(np.max(p["compromise"])) for p in ps)}
        c,_,_=J.choose(frames,ps,[anchor])
    else:c,_,_=J.choose(frames,ps,[])
    for d,p in zip(frames,ps):
        pp,cc=operational(d,p,c,name)
        assert D.feasible([d],[pp],cc,RAW_CAL,NOTICE_CAL)
    return c

def measure(d,p,c,name,run):
    pp,cc=operational(d,p,c,name)
    m,eps,alerts=T.measure(d,pp,cc,name,int(d.seed.iloc[0]))
    margin=np.maximum.reduce(list(D.margins_for(pp,cc).values()))
    y=d.episode.ge(0).to_numpy();pred=margin>0
    tn=int((~y&~pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum());tp=int((y&pred).sum())
    fpr,tpr,_=roc_curve(y,margin)
    # This is a retrospective curve statistic, never the deployed cutoff.
    at1=float(np.max(tpr[fpr<=.01]))
    e=pd.DataFrame(eps)
    r=dict(seed=run,name=name,test_seed=int(d.seed.iloc[0]),auc_roc=m["auc"],auc_pr=m["ap"],
           f1=f1_score(y,pred,zero_division=0),precision=precision_score(y,pred,zero_division=0),
           fpr=m["fpr"],window_recall=tp/max(tp+fn,1),episode_recall=m["recall"],
           macro_recall=float(e.groupby("attack").detected.mean().mean()),
           worst_class=float(e.groupby("attack").detected.mean().min()),
           raw_day=m["raw_day"],notice_day=m["notice_day"],budget_ok=m["budget_ok"],
           delay_s=float(e.delay_s.median()),tn=tn,fp=fp,fn=fn,tp=tp,detected=m["detected"],episodes=m["episodes"],
           recall_at_1pct_fpr=100*at1)
    for attack,key in ATTACK_MAP.items():r["rec_"+key]=100*float(e.loc[e.attack.eq(attack),"detected"].mean())
    r["compromise_recall"]=r["rec_slave_compromise"]
    r["typed_recall"]=float(e.typed.mean()) if name in ("Hybrid HGB-KIE","HGB + KIE","HGB (no processor)","HGB (no peer)") else np.nan
    for mode in ("truthful","partial","adaptive"):
        r["rec_"+mode]=100*float(e.loc[e.attack.eq("compromise")&e["mode"].eq(mode),"detected"].mean())
    e["run"]=run
    return r,e,margin


def score(root,models,run,phase,out):
    assert phase in ("stack",)+CAL_PHASES+("test",)
    b=None
    for g in GROUPS:
        v=joblib.load(models/f"expanded-fit-{run}-{g}"/"models.joblib")
        if b is None:b=v
        else:
            assert b["cols"]==v["cols"] and not set(b["est"])&set(v["est"])
            b["est"].update(v["est"]);b["hist"].update(v["hist"])
    d,x,c=load(root,run,phase);assert c==b["cols"]
    torch.set_num_threads(2)
    p=predict_world(d,x,b)
    d.to_pickle(out/"meta.pkl")
    np.savez_compressed(out/"raw.npz",**{n+"::"+h:z for n,q in p.items() for h,z in q.items()})
    print("SCORED",run,phase,len(d),flush=True)

def read_scores(root,run,phase):
    p=root/f"expanded-score-{run}-{phase}"
    d=pd.read_pickle(p/"meta.pkl")
    assert d.seed.nunique()==1 and int(d.seed.iloc[0])==seed_for(run,phase)
    q={}
    with np.load(p/"raw.npz",allow_pickle=False) as z:
        for key in z.files:
            n,h=key.split("::");q.setdefault(n,{})[h]=z[key]
    return d,q

def evaluate(root,models,run,out):
    start=time.perf_counter()
    d,p=read_scores(root,run,"stack");sx=stack_matrix(p)
    ix,y,w=sample(d,seed_for(run,"stack"));s=StandardScaler().fit(sx[ix])
    meta=LogisticRegression(max_iter=1000,random_state=68000+run)
    meta.fit(s.transform(sx[ix]),(y>0).astype(int),sample_weight=C.balance((y>0).astype(int),w))
    del d,p,sx
    def load_scores(phase):
        d,p=read_scores(root,run,phase)
        p["Meta-Ensemble"]={"all":meta.predict_proba(s.transform(stack_matrix(p)))[:,1]}
        return d,p
    cal=[load_scores(k) for k in CAL_PHASES];frames=[d for d,p in cal];preds=[p for d,p in cal];del cal
    cuts={};calrows=[]
    order=[n for n in ALL if n not in ("Hybrid HGB-KIE","Cascade")]+["Cascade","Hybrid HGB-KIE"]
    for n in order:
        anchor=cuts["HGB + KIE"] if n=="Hybrid HGB-KIE" else cuts["Cascade-Stage1"] if n=="Cascade" else None
        cuts[n]=calibrate(frames,[p[n] for p in preds],n,anchor)
        for d,p in zip(frames,preds):
            pp,cc=operational(d,p[n],cuts[n],n)
            m,_,_=T.measure(d,pp,cc,n,int(d.seed.iloc[0]));calrows.append(m)
        print("CAL",run,n,cuts[n],flush=True)
    del frames,preds
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    (out/"selection.json").write_text(json.dumps(dict(run=run,seeds={k:seed_for(run,k) for k in PHASES},
         profiles={k:profile_for(run,k) for k in PHASES},cuts=cuts,raw_cal=RAW_CAL,notice_cal=NOTICE_CAL),indent=2))
    d,p=load_scores("test");rows=[];eps=[];scores={}
    for n in ALL:
        r,e,z=measure(d,p[n],cuts[n],n,run);rows.append(r);eps.append(e);scores[n]=z
        print("TEST",run,n,r["episode_recall"],r["raw_day"],r["notice_day"],flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False);pd.concat(eps,ignore_index=True).to_csv(out/"episodes.csv",index=False)
    np.savez_compressed(out/"scores.npz",y=d.episode.ge(0).to_numpy().astype(np.uint8),
         attack=d.attack.map(ATTACK_MAP).fillna("none").to_numpy(dtype="U32"),nid=d.nid.to_numpy(),t=d.t.to_numpy(),
         kie_received=d.kie_received.to_numpy(),**{f"score_{i}":scores[n].astype(np.float64) for i,n in enumerate(ALL)})
    for g,f in (("classic","importance.csv"),("neural","training.csv")):
        (out/f).write_bytes((models/f"expanded-fit-{run}-{g}"/f).read_bytes())
    (out/"runtime.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("prepare","fit","score","evaluate"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--models",type=Path)
    p.add_argument("--run",type=int,choices=RUNS,required=True);p.add_argument("--phase",choices=PHASES)
    p.add_argument("--group",choices=GROUPS);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.command=="prepare":prepare(a.root,a.run,a.output)
    elif a.command=="fit":fit_group(a.root,a.run,a.group,a.output)
    elif a.command=="score":score(a.root,a.models,a.run,a.phase,a.output)
    else:evaluate(a.root,a.models,a.run,a.output)
if __name__=="__main__":main()
