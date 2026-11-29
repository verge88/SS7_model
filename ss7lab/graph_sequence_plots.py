"""Paired v0.40 summaries using the original publication plot style."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from . import graph_sequence as A
from . import expanded_multiseed as E
from . import plot_ss7_print as P

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--audit",type=Path,required=True);a=p.parse_args()
    o=a.out;o.mkdir(parents=True,exist_ok=True)
    ds=[];es=[]
    for r in E.RUNS:
        for i,n in enumerate(A.NAMES):
            q=a.root/f"graph-eval-{r}-{i}"
            d=pd.read_csv(q/"metrics.csv");e=pd.read_csv(q/"episodes.csv")
            assert len(d)==6 and len(e)==336 and d.name.eq(n).all() and d.seed.eq(r).all()
            assert d.test_seed.eq(A.seed_for(r,A.TEST[0])).all()
            ds.append(d);es.append(e)
    df=pd.concat(ds,ignore_index=True);ep=pd.concat(es,ignore_index=True)
    assert len(df)==300 and len(ep)==16800
    assert not df.duplicated(["seed","condition","name"]).any()
    keys=["run","seed","episode","attack","role","mode","severity"]
    ref=ep[(ep.model==A.NAMES[0])&(ep.condition==A.CONDS[0])][keys].sort_values(["run","episode"]).reset_index(drop=True)
    for n in A.NAMES:
        for c in A.CONDS:
            q=ep[(ep.model==n)&(ep.condition==c)][keys].sort_values(["run","episode"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(ref,q,check_dtype=False)
    mets=["episode_recall","macro_recall","worst_class","f1","fpr","raw_day","notice_day","budget_ok","compromise_typed","typed_truthful","typed_partial","typed_adaptive","rec_irsf","rec_sms_intercept","rec_location_track","rec_signaling_dos","delay_s"]
    z=df.groupby(["name","condition"])[mets].agg(["mean","std"]);z.columns=["_".join(v) for v in z.columns];z=z.reset_index()
    worst=df.groupby(["name","seed"],as_index=False).agg(min_recall=("episode_recall","min"),min_truthful=("typed_truthful","min"),min_compromise=("compromise_typed","min"),all_budgets=("budget_ok","min"),max_raw=("raw_day","max"))
    w=worst.groupby("name")[["min_recall","min_truthful","min_compromise","all_budgets","max_raw"]].agg(["mean","std"]);w.columns=["_".join(v) for v in w.columns];w=w.reset_index()
    rows=[]
    pairs=[(A.NAMES[0],A.NAMES[2]),(A.NAMES[1],A.NAMES[0]),(A.NAMES[1],A.NAMES[2]),(A.NAMES[0],A.NAMES[3]),(A.NAMES[1],A.NAMES[4])]
    for c in A.CONDS:
        for met in ("episode_recall","compromise_typed","typed_truthful","raw_day","f1"):
            q=df[df.condition.eq(c)].pivot(index="seed",columns="name",values=met);rr=[]
            for n,b in pairs:
                v=(q[n]-q[b]).to_numpy();assert len(v)==10 and np.isfinite(v).all()
                pp=float(wilcoxon(v).pvalue) if np.any(v) else 1.
                boot=np.random.default_rng(40001).choice(v,(10000,len(v)),replace=True).mean(1)
                rr.append(dict(condition=c,metric=met,a=n,b=b,delta=v.mean(),sd=v.std(ddof=1),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p_raw=pp))
            last=0.
            for i,r in enumerate(sorted(rr,key=lambda v:v["p_raw"])):
                last=max(last,min(1.,(len(rr)-i)*r["p_raw"]));r["p_holm"]=last
            rows.extend(rr)
    sig=pd.DataFrame(rows)
    audit=pd.concat([pd.read_csv(a.audit/f"graph-audit-{r}"/"observability.csv") for r in E.RUNS],ignore_index=True)
    assert len(audit)==90 and audit.groupby("run").size().eq(9).all()
    assert audit[audit.kind.eq("truthful")].shape[0]==80
    audit.to_csv(o/"observability.csv",index=False)
    audit_summary=audit.groupby("kind")[["changed_fraction","mean_scaled_delta"]].agg(["mean","std"])
    audit_summary.to_csv(o/"observability_summary.csv")
    print("OBSERVABILITY_SUMMARY\\n",audit_summary.to_string(),flush=True)
    for name,q in (("all_seed_metrics",df),("all_seed_episodes",ep),("mean_std",z),("worst_per_run",worst),("worst_mean_std",w),("significance",sig)):
        q.to_csv(o/(name+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"graph_sequence.xlsx",engine="openpyxl") as wr:
        for name,q in (("Mean SD",z),("Worst",w),("All runs",df),("Paired",sig),("Observability",audit)):
            q.to_excel(wr,sheet_name=name,index=False)
    print("GRAPH_SUMMARY\n",z[["name","condition","episode_recall_mean","episode_recall_std","compromise_typed_mean","typed_truthful_mean","f1_mean","raw_day_mean","notice_day_mean","budget_ok_mean"]].to_string(index=False),flush=True)
    print("WORST\n",w.to_string(index=False),flush=True)
    print("PAIRED\n",sig.to_string(index=False),flush=True)
    P.apply_style();save=P.Out(str(o/"plots"))
    labels=["Номинал","25 %","0 %","Фон","25 % + фон","0 % + фон"]
    for i,metrics in enumerate([(("episode_recall","Полнота, %",100),("compromise_typed","Полнота компрометации, %",1)),(("typed_truthful","Полнота Truthful, %",1),("f1","F1 по окнам",1)),(("raw_day","Первичные ложные тревоги/сут.",1),("notice_day","Ложные уведомления/сут.",1)),(("budget_ok","Соблюдение бюджета, %",100),("macro_recall","Макрополнота, %",100))]):
        fig,axes=P.plt.subplots(1,2,figsize=(P.W2,4.2))
        for ax,(met,lab,scale) in zip(axes,metrics):
            for j,n in enumerate(A.NAMES):
                q=z[z.name.eq(n)].set_index("condition").loc[list(A.CONDS)]
                y=q[met+"_mean"].to_numpy()*scale;sd=q[met+"_std"].to_numpy()*scale
                ax.errorbar(np.arange(6)+(j-2)*.05,y,yerr=np.vstack([np.minimum(y,sd),sd]),color=["black","black","#666666","#999999","#999999"][j],ls=["-","--","-.","-",":"][j],marker=["*","^","s","o","D"][j],ms=4,capsize=2,lw=1,label=n)
            ax.set_xticks(range(6),labels,rotation=30,ha="right",fontsize=7);ax.set_ylabel(lab)
            if met in ("raw_day","notice_day"):
                ax.axhline(20 if met=="raw_day" else 2,color="#888888",ls=":");ax.set_yscale("symlog",linthresh=1)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=2,fontsize=7)
        fig.tight_layout(rect=(0,.18,1,1));save(fig,["41_graph_recall","42_graph_truthful_f1","43_graph_false_alerts","44_graph_budget"][i])
if __name__=="__main__":main()
