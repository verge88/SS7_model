"""Publication figures and empirical-reference/sensitivity tables for v0.37."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from . import empirical_calibration as C
from . import expanded_multiseed as E
from . import plot_ss7_print as P

def mean_sd(df,groups,metrics):
    z=df.groupby(groups)[metrics].agg(["mean","std","count"])
    z.columns=["_".join(v) for v in z.columns]
    return z.reset_index()

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,required=True);a.add_argument("--validation",type=Path,required=True)
    a.add_argument("--sensitivity",type=Path,required=True);a.add_argument("--config",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    o=a.out;o.mkdir(parents=True,exist_ok=True)
    config=json.loads((a.config/"calibration.json").read_text())
    (o/"calibration.json").write_text(json.dumps(config,indent=2))
    knots=pd.read_csv(a.config/"empirical_cdf.csv");knots.to_csv(o/"empirical_cdf.csv",index=False)
    val=pd.concat([pd.read_csv(p/"validation.csv") for p in sorted(a.validation.glob("empirical-validation-*"))],ignore_index=True)
    curves=pd.concat([pd.read_csv(p/"validation_cdf.csv") for p in sorted(a.validation.glob("empirical-validation-*"))],ignore_index=True)
    assert len(val)==20 and len(curves)==200
    assert val.groupby("run").digest.nunique().eq(1).all()
    assert val.groupby("condition").run.nunique().eq(10).all()
    vstats=mean_sd(val,["condition"],["mean_holding","fit_mae","holdout_mae","other_sample_mae","peak_access_hour_pct","max_total_util_pct","kie_delivery_pct"])
    val.to_csv(o/"empirical_validation_runs.csv",index=False);curves.to_csv(o/"empirical_validation_cdf.csv",index=False)
    vstats.to_csv(o/"empirical_validation_mean_sd.csv",index=False)
    old=pd.read_csv(a.root/"all_seed_metrics.csv")
    names=["Hybrid HGB-KIE","HGB + KIE"]
    base=old[old.name.isin(names)].assign(condition="nominal")
    all_s=[base];eps=[]
    for r in E.RUNS:
        for c in C.CONDITIONS:
            p=a.sensitivity/f"empirical-sensitivity-{r}-{c}"
            q=pd.read_csv(p/"metrics.csv")
            assert len(q)==2 and q.seed.eq(r).all() and q.test_seed.eq(C.seed_for(r,"test")).all() and q.condition.eq(c).all()
            all_s.append(q);eps.append(pd.read_csv(p/"episodes.csv"))
    df=pd.concat(all_s,ignore_index=True);ep=pd.concat(eps,ignore_index=True)
    assert len(df)==80 and not df.duplicated(["seed","name","condition"]).any()
    assert len(ep)==60*56
    df.to_csv(o/"sensitivity_all_runs.csv",index=False);ep.to_csv(o/"sensitivity_episodes.csv",index=False)
    mets=["episode_recall","macro_recall","f1","fpr","raw_day","notice_day","budget_ok","rec_slave_compromise","rec_truthful","rec_partial","rec_adaptive","rec_irsf","rec_sms_intercept","delay_s"]
    z=mean_sd(df,["name","condition"],mets);z.to_csv(o/"sensitivity_mean_sd.csv",index=False)
    rs=[]
    for name in names:
        for met in ("episode_recall","rec_slave_compromise","rec_truthful","raw_day"):
            q=df[df.name.eq(name)].pivot(index="seed",columns="condition",values=met)
            pairs=[]
            for c in C.CONDITIONS:
                delta=(q[c]-q["nominal"]).to_numpy()
                assert len(delta)==10 and np.isfinite(delta).all()
                p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.
                boot=np.random.default_rng(37001).choice(delta,(10000,len(delta)),replace=True).mean(1)
                pairs.append(dict(name=name,metric=met,condition=c,mean_delta=delta.mean(),sd=delta.std(ddof=1),
                    ci_lo=np.quantile(boot,.025),ci_hi=np.quantile(boot,.975),p_raw=p))
            last=0.
            for i,r in enumerate(sorted(pairs,key=lambda v:v["p_raw"])):
                last=max(last,min(1.,(len(pairs)-i)*r["p_raw"]));r["p_holm"]=last
            rs.extend(pairs)
    sig=pd.DataFrame(rs);sig.to_csv(o/"sensitivity_significance.csv",index=False)
    with pd.ExcelWriter(o/"empirical_calibration.xlsx",engine="openpyxl") as w:
        for name,q in (("Empirical CDF",knots),("Validation summary",vstats),("Validation runs",val),("Sensitivity summary",z),("Sensitivity runs",df),("Paired tests",sig)):
            q.to_excel(w,sheet_name=name,index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes="B2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(40,max(14,max(len(str(c.value or "")) for c in col)+2))
    print("VALIDATION_SUMMARY\n",vstats.to_string(index=False),flush=True)
    print("SENSITIVITY_SUMMARY\n",z.to_string(index=False),flush=True)
    print("SENSITIVITY_PAIRED\n",sig.to_string(index=False),flush=True)
    P.apply_style();save=P.Out(str(o/"plots"))
    fig,ax=P.plt.subplots(figsize=(P.W2*.82,3.8))
    x=np.geomspace(1,5000,600)
    ax.plot(x,C.baseline_cdf(x),color="#888888",ls="--",label="Исходная модель")
    ax.plot(x,C.cdf(config["parameters"],x),color="black",label="Откалиброванная модель")
    f=knots.purpose.eq("fit")
    ax.scatter(knots.seconds[f],knots.empirical_148[f],marker="o",facecolors="black",edgecolors="black",label="Эталон: подгонка")
    ax.scatter(knots.seconds[~f],knots.empirical_148[~f],marker="o",facecolors="white",edgecolors="black",label="Эталон: отложенные точки")
    ax.scatter(knots.seconds,knots.empirical_315,marker="x",color="#666666",label="Другая выборка (315 с)")
    ax.set(xscale="log",xlabel="Длительность соединения, с",ylabel="F(t)",ylim=(0,1.04));ax.legend(fontsize=7)
    P._layout(fig);save(fig,"29_empirical_holding_cdf")
    fig,axes=P.plt.subplots(1,2,figsize=(P.W2,3.4))
    for ax,met,label in zip(axes,["holdout_mae","other_sample_mae"],["Ошибка по отложенным точкам, п. п.","Ошибка по другой выборке, п. п."]):
        q=val.pivot(index="run",columns="condition",values=met)*100
        for _,r in q.iterrows():ax.plot([0,1],[r.original,r.nominal],color="#888888",lw=.8,marker="o",ms=3)
        ax.plot([0,1],[q.original.mean(),q.nominal.mean()],color="black",lw=2,marker="s",label="Среднее")
        ax.set_xticks([0,1],["Исходная","Калиброванная"]);ax.set_ylabel(label)
    P._layout(fig);save(fig,"30_empirical_validation")
    order=["nominal","weak","zero","background"]
    labels=["Номинал","25 %","0 %","Фоновая нагрузка"]
    fig,axes=P.plt.subplots(1,2,figsize=(P.W2,3.8))
    for ax,met,lab,scale in [(axes[0],"episode_recall","Полнота по эпизодам, %",100),(axes[1],"rec_truthful","Полнота Truthful, %",1)]:
        for i,name in enumerate(names):
            q=z[z.name.eq(name)].set_index("condition").loc[order]
            ax.errorbar(np.arange(4)+(.06 if i else -.06),q[met+"_mean"]*scale,yerr=q[met+"_std"]*scale,marker=("s" if i else "*"),ls=("--" if i else "-"),color=("#777777" if i else "black"),capsize=3,label=name)
        ax.set_xticks(range(4),labels,rotation=25,ha="right");ax.set_ylabel(lab)
    axes[0].legend(fontsize=7);P._layout(fig);save(fig,"31_processor_sensitivity_recall")
    fig,axes=P.plt.subplots(1,2,figsize=(P.W2,3.8))
    for ax,met,lab,scale in [(axes[0],"raw_day","Первичные ложные тревоги/сут.",1),(axes[1],"budget_ok","Соблюдение бюджета, %",100)]:
        for i,name in enumerate(names):
            q=z[z.name.eq(name)].set_index("condition").loc[order]
            ax.errorbar(np.arange(4)+(.06 if i else -.06),q[met+"_mean"]*scale,yerr=q[met+"_std"]*scale,marker=("s" if i else "*"),ls=("--" if i else "-"),color=("#777777" if i else "black"),capsize=3,label=name)
        ax.set_xticks(range(4),labels,rotation=25,ha="right");ax.set_ylabel(lab)
    axes[0].axhline(20,color="#888888",ls=":");axes[0].legend(fontsize=7)
    P._layout(fig);save(fig,"32_processor_sensitivity_budget")
if __name__=="__main__":main()
