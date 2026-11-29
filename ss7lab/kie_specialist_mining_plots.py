"""Paired pilot summary, diagnostic score separability and transport overhead."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from . import kie_specialist_mining as K
from . import plot_ss7_print as P

def stats(d,groups,cols):
    q=d.groupby(groups)[cols].agg(["mean","std","count"])
    q.columns=["_".join(v) for v in q.columns]
    return q.reset_index()

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,required=True);a.add_argument("--scores",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=a.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
    ds=[];es=[];diagnostics=[]
    for run in K.RUNS:
        for i,n in enumerate(K.NAMES):
            p=a.root/f"kie44-eval-{run}-{i}"
            d=pd.read_csv(p/"metrics.csv");e=pd.read_csv(p/"episodes.csv")
            assert len(d)==3 and len(e)==168 and d.name.eq(n).all() and d.seed.eq(run).all()
            assert d.test_seed.eq(K.seed_for(run,K.TEST[0])).all()
            ds.append(d);es.append(e)
        for phase in K.TEST:
            p=a.scores/f"kie44-score-{run}-{phase}"
            diagnostics.append(pd.read_csv(p/"diagnostic.csv"))
    df=pd.concat(ds,ignore_index=True);ep=pd.concat(es,ignore_index=True)
    di=pd.concat(diagnostics,ignore_index=True)
    assert len(df)==75 and len(ep)==4200 and len(di)==1125
    assert not df.duplicated(["seed","condition","name"]).any()
    keys=["run","seed","episode","attack","role","mode","severity"]
    ref=ep[(ep.model==K.NAMES[0])&(ep.condition==K.CONDS[0])][keys].sort_values(["run","episode"]).reset_index(drop=True)
    for n in K.NAMES:
        for c in K.CONDS:
            q=ep[(ep.model==n)&(ep.condition==c)][keys].sort_values(["run","episode"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(ref,q,check_dtype=False)
    mets=["episode_recall","macro_recall","worst_class","f1","fpr","raw_day","notice_day","budget_ok","compromise_typed","typed_truthful","typed_partial","typed_adaptive","rec_irsf","rec_sms_intercept","rec_location_track","rec_signaling_dos","delay_s"]
    z=stats(df,["name","condition"],mets)
    v=stats(di,["group","condition","mode","role"],["auc","ap","tpr_at_fpr_001"])
    worst=df.groupby(["name","seed"],as_index=False).agg(min_recall=("episode_recall","min"),min_truthful=("typed_truthful","min"),min_compromise=("compromise_typed","min"),all_budgets=("budget_ok","min"),max_raw=("raw_day","max"))
    w=stats(worst,["name"],["min_recall","min_truthful","min_compromise","all_budgets","max_raw"])
    pairs=[]
    for cond in K.CONDS:
        for metric in ("episode_recall","compromise_typed","typed_truthful","raw_day","f1"):
            q=df[df.condition.eq(cond)].pivot(index="seed",columns="name",values=metric)
            for i,j in ((1,0),(2,1),(3,2),(4,3),(4,0)):
                delta=(q[K.NAMES[i]]-q[K.NAMES[j]]).to_numpy()
                assert len(delta)==5
                pairs.append(dict(condition=cond,metric=metric,a=K.NAMES[i],b=K.NAMES[j],mean_delta=delta.mean(),sd=delta.std(ddof=1),
                    min_delta=delta.min(),max_delta=delta.max(),wins=int((delta>0).sum()),ties=int((delta==0).sum())))
    pair=pd.DataFrame(pairs)
    for n,q in (("all_seed_metrics",df),("all_seed_episodes",ep),("mean_std",z),("diagnostic_all",di),("diagnostic_mean_std",v),("paired_deltas",pair),("worst_mean_std",w)):
        q.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"kie_specialist_mining.xlsx",engine="openpyxl") as wr:
        for n,q in (("Mean SD",z),("Worst",w),("Paired",pair),("Diagnostics",v),("All runs",df)):
            q.to_excel(wr,sheet_name=n,index=False)
    print("SPECIALIST_MINING_SUMMARY\n",z[["name","condition","episode_recall_mean","episode_recall_std","compromise_typed_mean","typed_truthful_mean","f1_mean","raw_day_mean","notice_day_mean","budget_ok_mean"]].to_string(index=False),flush=True)
    print("WORST\n",w.to_string(index=False),flush=True)
    print("DIAGNOSTIC\n",v[v.role.eq("all")].to_string(index=False),flush=True)
    print("PAIRED\n",pair.to_string(index=False),flush=True)
    P.apply_style();save=P.Out(str(o/"plots"))
    labels=["Номинал","0 %","25 % + фон"]
    for i,metrics in enumerate([(("episode_recall","Полнота, %",100),("typed_truthful","Полнота Truthful, %",1)),(("raw_day","Первичные ложные тревоги/сут.",1),("budget_ok","Соблюдение бюджета, %",100))]):
        fig,axes=P.plt.subplots(1,2,figsize=(P.W2,4.0))
        for ax,(met,lab,scale) in zip(axes,metrics):
            for j,n in enumerate(K.NAMES):
                q=z[z.name.eq(n)].set_index("condition").loc[list(K.CONDS)]
                y=q[met+"_mean"].to_numpy()*scale;sd=q[met+"_std"].to_numpy()*scale
                ax.errorbar(np.arange(3)+(j-2)*.05,y,yerr=np.vstack([np.minimum(y,sd),sd]),color=["#777777","black","#555555","#aaaaaa","#333333"][j],ls=["--","-","-.",":","--"][j],marker=["o","*","s","D","^"][j],capsize=3,lw=1,label=n)
            ax.set_xticks(range(3),labels,rotation=20);ax.set_ylabel(lab)
            if met=="raw_day":ax.axhline(20,color="#888888",ls=":")
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=2,fontsize=7)
        fig.tight_layout(rect=(0,.17,1,1));save(fig,["57_specialist_recall","58_specialist_budget"][i])
    fig,axes=P.plt.subplots(1,2,figsize=(P.W2,3.8))
    for ax,met,lab in zip(axes,["auc","tpr_at_fpr_001"],["ROC-AUC","TPR при FPR ≤ 0,1%"]):
        for j,g in enumerate(K.DIAGS):
            q=v[v.role.eq("all")&v["mode"].eq("truthful")&v.group.eq(g)].set_index("condition").loc[list(K.CONDS)]
            ax.errorbar(np.arange(3)+(j-2)*.06,q[met+"_mean"],yerr=q[met+"_std"],color=["#777777","black","#aaaaaa","#555555","#333333"][j],marker=["o","*","s","D","^"][j],ls=["--","-",":","-.","--"][j],capsize=3,label=g)
        ax.set_xticks(range(3),labels,rotation=20);ax.set_ylabel(lab)
    axes[0].legend(fontsize=7);P._layout(fig);save(fig,"59_specialist_separability")
    fig,ax=P.plt.subplots(figsize=(P.W2,3.6))
    labels=list(K.NAMES)
    q=w.set_index("name").loc[labels]
    ax.bar(np.arange(len(labels)),q.all_budgets_mean*100,color=["#888888","#bbbbbb","#333333","#eeeeee","#555555"],edgecolor="black")
    ax.set_xticks(np.arange(len(labels)),labels,rotation=20,ha="right",fontsize=7)
    ax.set_ylabel("Соблюдение бюджета во всех режимах, %");ax.set_ylim(0,105)
    P._layout(fig);save(fig,"60_specialist_joint_budget")
if __name__=="__main__":main()
