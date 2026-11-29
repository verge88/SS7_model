"""Publication figures for the paired robust-detector experiment."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from . import robust_processor as R
from . import expanded_multiseed as E
from . import plot_ss7_print as P

LABELS=dict(zip(R.ALL,["Устойчивый HGB","Устойчивый гибрид","HGB без ЦП","Гибрид сетевых признаков","Номинальный HGB","Номинальный гибрид"]))
METRICS=("episode_recall","macro_recall","worst_class","window_recall","f1","precision","fpr","raw_day","notice_day","budget_ok","delay_s","typed_recall","compromise_recall","compromise_typed","rec_truthful","rec_partial","rec_adaptive","typed_truthful","typed_partial","typed_adaptive","rec_irsf","rec_sms_intercept","rec_location_track","rec_signaling_dos")
CONTRASTS=((R.NAMES[0],R.FROZEN[0]),(R.NAMES[1],R.FROZEN[1]),(R.NAMES[3],R.NAMES[1]),(R.NAMES[2],R.NAMES[0]),(R.NAMES[3],R.NAMES[2]))

def aggregate(root,out):
    frames=[];episodes=[];cals=[]
    for run in E.RUNS:
        for name in R.ALL:
            p=root/f"robust-eval-{run}-{R.ALL.index(name)}"
            df=pd.read_csv(p/"metrics.csv");ep=pd.read_csv(p/"episodes.csv")
            assert len(df)==5 and df.seed.eq(run).all() and df.name.eq(name).all() and df.episodes.eq(56).all()
            assert set(df.condition)==set(R.CONDITIONS)
            assert df.test_seed.eq(R.seed_for(run,R.TEST[0])).all()
            assert len(ep)==280
            frames.append(df);episodes.append(ep)
            if name in R.NAMES:
                q=pd.read_csv(p/"calibration.csv");assert len(q)==8 and q.budget_ok.eq(1).all()
                assert q.groupby("condition").size().eq(2).all()
                cals.append(q)
    d=pd.concat(frames,ignore_index=True);ep=pd.concat(episodes,ignore_index=True);cal=pd.concat(cals,ignore_index=True)
    assert len(d)==300 and not d.duplicated(["seed","condition","name"]).any()
    assert len(ep)==16800 and not ep.duplicated(["run","condition","model","episode"]).any()
    keys=["run","seed","episode","attack","role","mode","severity"]
    ref=ep[(ep.model==R.ALL[0])&(ep.condition==R.CONDITIONS[0])][keys].sort_values(["run","episode"]).reset_index(drop=True)
    for name in R.ALL:
        for condition in R.CONDITIONS:
            q=ep[(ep.model==name)&(ep.condition==condition)][keys].sort_values(["run","episode"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(ref,q,check_dtype=False)
    z=d.groupby(["name","condition"])[list(METRICS)].agg(["mean","std","count"]);z.columns=["_".join(v) for v in z.columns];z=z.reset_index()
    # Joint budget success is per repeat, not a pooled window rate.
    worst=d.groupby(["name","seed"],as_index=False).agg(min_recall=("episode_recall","min"),min_compromise=("compromise_recall","min"),min_truthful_typed=("typed_truthful","min"),max_raw=("raw_day","max"),max_notice=("notice_day","max"),all_budgets=("budget_ok","min"))
    w=worst.groupby("name").agg({k:["mean","std"] for k in ["min_recall","min_compromise","min_truthful_typed","max_raw","max_notice","all_budgets"]})
    w.columns=["_".join(v) for v in w.columns];w=w.reset_index()
    sig=[]
    for cond in R.CONDITIONS:
        for met in ("episode_recall","compromise_typed","raw_day","f1"):
            q=d[d.condition.eq(cond)].pivot(index="seed",columns="name",values=met)
            pairs=[]
            for a,b in CONTRASTS:
                v=(q[a]-q[b]).to_numpy();assert len(v)==10 and np.isfinite(v).all()
                p=float(wilcoxon(v).pvalue) if np.any(v) else 1.
                boot=np.random.default_rng(38001).choice(v,(10000,len(v)),replace=True).mean(1)
                pairs.append(dict(condition=cond,metric=met,a=a,b=b,n=len(v),mean_delta=v.mean(),sd=v.std(ddof=1),
                    ci_lo=np.quantile(boot,.025),ci_hi=np.quantile(boot,.975),p_raw=p))
            last=0.
            for i,r in enumerate(sorted(pairs,key=lambda v:v["p_raw"])):
                last=max(last,min(1.,(len(pairs)-i)*r["p_raw"]));r["p_holm"]=last
            sig.extend(pairs)
    sig=pd.DataFrame(sig)
    for name,q in (("all_seed_metrics",d),("all_seed_episodes",ep),("calibration",cal),("mean_std",z),("worst_per_run",worst),("worst_mean_std",w),("significance",sig)):
        q.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(out/"robust_processor.xlsx",engine="openpyxl") as wr:
        for name,q in (("Mean SD",z),("Worst conditions",w),("All runs",d),("CAL",cal),("Paired",sig),("Worst per run",worst)):
            q.to_excel(wr,sheet_name=name,index=False)
        for ws in wr.book.worksheets:
            ws.freeze_panes="C2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(42,max(14,max(len(str(c.value or "")) for c in col)+2))
    print("ROBUST_SUMMARY\n",z[["name","condition","episode_recall_mean","episode_recall_std","compromise_recall_mean","compromise_typed_mean","typed_truthful_mean","f1_mean","raw_day_mean","notice_day_mean","budget_ok_mean"]].to_string(index=False),flush=True)
    print("WORST_SUMMARY\n",w.to_string(index=False),flush=True)
    print("PAIRED\n",sig.to_string(index=False),flush=True)
    return z,w

def plots(z,w,out):
    P.apply_style();save=P.Out(str(out))
    labels=["Номинал","25 %","0 %","Фоновая","25 % + фон"]
    styles=[("black","--","s"),("black","-","*"),("#777777",":","D"),("#333333","-.","^"),("#999999","--","o"),("#999999","-","v")]
    def panel(ax,met,label,scale=1,log=False,budget=None):
        for i,n in enumerate(R.ALL):
            q=z[z.name.eq(n)].set_index("condition").loc[list(R.CONDITIONS)]
            y=q[met+"_mean"].to_numpy()*scale;sd=q[met+"_std"].to_numpy()*scale
            c,ls,m=styles[i]
            x=np.arange(len(y))+(i-2.5)*.045
            # The raw/notice plot uses symlog to preserve true zeros.
            ax.errorbar(x,y,yerr=np.vstack([np.minimum(y,sd),sd]),color=c,ls=ls,marker=m,ms=4,capsize=2,linewidth=1,label=LABELS[n])
        ax.set_xticks(range(len(labels)),labels,rotation=26,ha="right",fontsize=7)
        ax.set_ylabel(label)
        if log:ax.set_yscale("symlog",linthresh=1)
        if budget is not None:ax.axhline(budget,color="#999999",ls=":",lw=.75)
    for i,metrics in enumerate([
        [("episode_recall","Полнота по эпизодам, %",100,False,None),("compromise_typed","Типизированная полнота компрометации, %",1,False,None)],
        [("typed_truthful","Типизированная полнота Truthful, %",1,False,None),("f1","F1 по окнам",1,False,None)],
        [("raw_day","Первичные ложные тревоги/сут.",1,True,20),("notice_day","Ложные уведомления/сут.",1,True,2)],
        [("budget_ok","Соблюдение бюджета, %",100,False,None),("macro_recall","Макрополнота по эпизодам, %",100,False,None)]
    ]):
        fig,axes=P.plt.subplots(1,2,figsize=(P.W2,4.2))
        for ax,q in zip(axes,metrics):panel(ax,*q)
        handles,leg=axes[0].get_legend_handles_labels()
        fig.legend(handles,leg,loc="lower center",ncol=2,fontsize=7)
        fig.tight_layout(rect=(0,.18,1,1))
        save(fig,["33_robust_recall","34_robust_typed_f1","35_robust_alerts","36_robust_budget_macro"][i])
    assert len(save.saved)==4

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    z,w=aggregate(a.root,a.out);plots(z,w,a.out/"plots")
if __name__=="__main__":main()
