"""Publication plots and mean +/- sample SD from the ten complete repetitions.
Reuse the unchanged prior SS7 plotting module; adapt only the data contract.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve,precision_recall_curve
from . import expanded_multiseed as B
from . import plot_ss7_print as P

def stats(all_df,out):
    cols=[c for c in all_df.select_dtypes(include="number") if c not in ("seed","test_seed")]
    g=all_df.groupby("name")[cols]
    mu=g.mean().reindex(B.ALL);sd=g.std(ddof=1).reindex(B.ALL);n=g.count().reindex(B.ALL)
    data=[]
    for a in B.ALL:
        for c in cols:data.append(dict(model=a,metric=c,n=int(n.loc[a,c]),mean=mu.loc[a,c],sd=sd.loc[a,c]))
    pd.DataFrame(data).to_csv(out/"mean_std_numeric.csv",index=False)
    display=["episode_recall","macro_recall","worst_class","window_recall","f1","precision","auc_roc","auc_pr","fpr",
             "raw_day","notice_day","delay_s","budget_ok","typed_recall"]+["rec_"+k for k in B.ATTACK_MAP.values()]+["rec_truthful","rec_partial","rec_adaptive"]
    pct={"episode_recall","macro_recall","worst_class","window_recall","fpr","typed_recall","budget_ok"}
    rows=[]
    for a in B.ALL:
        r={"Модель":a}
        for c in display:
            scale=100 if c in pct else 1
            digits=4 if c in ("auc_roc","auc_pr","f1","precision","fpr") else 2
            label=c+(" (%)" if c in pct or c.startswith("rec_") else "")
            r[label]=f"{scale*mu.loc[a,c]:.{digits}f} ± {scale*sd.loc[a,c]:.{digits}f}" if n.loc[a,c]>=2 else "—"
        rows.append(r)
    tab=pd.DataFrame(rows);tab.to_csv(out/"table_mean_std.csv",index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(out/"tables_mean_std.xlsx",engine="openpyxl") as writer:
        tab.to_excel(writer,sheet_name="Mean ± SD",index=False)
        pd.DataFrame(data).to_excel(writer,sheet_name="Numeric",index=False)
        all_df.to_excel(writer,sheet_name="All 10 runs",index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes="B2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                letter=col[0].column_letter
                ws.column_dimensions[letter].width=min(45,max(14,max(len(str(cell.value or "")) for cell in col)+2))
    print("MEAN_STD\n",tab[["Модель","episode_recall (%)","macro_recall (%)","worst_class (%)","f1","fpr (%)","raw_day","notice_day","budget_ok (%)"]].to_string(index=False),flush=True)

def significance(df):
    # Predeclared primary comparison: episode recall, new model vs each of ten reference models.
    # Secondary controls are included separately in the same family for transparency.
    pairs=[("Hybrid HGB-KIE",n,"episode_recall") for n in B.ALL if n!="Hybrid HGB-KIE"]
    pairs.append(("Cascade","Cascade-Stage1","episode_recall"))
    rows=[]
    for a,b,met in pairs:
        v=df.pivot(index="seed",columns="name",values=met)
        x=v[a].to_numpy();y=v[b].to_numpy();z=x-y
        assert len(z)==10
        p=float(wilcoxon(x,y,alternative="two-sided",method="auto").pvalue) if np.any(z) else 1.
        boot=np.random.default_rng(63001).choice(z,(10000,len(z)),replace=True).mean(1)
        rows.append(dict(a=a,b=b,metric=met,n_seeds=len(z),a_better=int((z>0).sum()),
            median_a=float(np.median(x)),median_b=float(np.median(y)),delta_median=float(np.median(x)-np.median(y)),
            mean_delta=float(z.mean()),ci_lo=float(np.quantile(boot,.025)),ci_hi=float(np.quantile(boot,.975)),p_two_sided=p))
    last=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x["p_two_sided"])):
        last=max(last,min(1.,(len(rows)-i)*r["p_two_sided"]));r["p_two_holm"]=last
    return pd.DataFrame(rows)

def bars(df,save,models,metrics,name):
    fig,axes=P.plt.subplots(1,len(metrics),figsize=(P.W2,3.8),squeeze=False)
    for ax,(met,lab,scale) in zip(axes.ravel(),metrics):
        g=df.groupby("name")[met]
        mu=[scale*g.mean().get(n,np.nan) for n in models];sd=[scale*g.std().get(n,np.nan) for n in models]
        ax.bar(range(len(models)),mu,yerr=sd,capsize=2,color=[P.st(n,i)["c"] for i,n in enumerate(models)],
               hatch=[P.st(n,i)["h"] for i,n in enumerate(models)],edgecolor="black",linewidth=.55)
        ax.set_xticks(range(len(models)),[P.MODEL_LABEL.get(n,n) for n in models],rotation=35,ha="right",fontsize=6.5)
        ax.set_ylabel(lab)
    P._layout(fig);save(fig,name)

def mean_curves(files,save,kind,zoom=False):
    fig,ax=P.plt.subplots(figsize=(P.W2*.77,4.0))
    grid=np.linspace(0,.1 if zoom else 1,501)
    for i,name in enumerate(B.NAMES):
        a=[]
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                y=z["y"];s=z[f"score_{B.ALL.index(name)}"]
                if kind=="roc":
                    x,v,_=roc_curve(y,s);a.append(np.interp(grid,x,v))
                else:
                    v,x,_=precision_recall_curve(y,s);a.append(np.interp(grid,x[::-1],v[::-1]))
        a=np.array(a);mu=a.mean(0);sd=a.std(0,ddof=1);k=P.st(name,i)
        ax.plot(grid,mu,color=k["c"],ls=k["ls"],label=P.MODEL_LABEL.get(name,name))
        if name=="Hybrid HGB-KIE":ax.fill_between(grid,np.maximum(0,mu-sd),np.minimum(1,mu+sd),color=k["c"],alpha=.13)
    ax.set(xlim=(grid[0],grid[-1]),ylim=(0,1.02),xlabel="FPR" if kind=="roc" else "Полнота по окнам",ylabel="TPR" if kind=="roc" else "Точность по окнам")
    ax.legend(fontsize=6.2,ncol=2,loc="lower right" if kind=="roc" else "lower left")
    if zoom:ax.xaxis.set_major_formatter(P.PercentFormatter(xmax=1))
    save(fig,("02_roc_zoom" if zoom else "01_roc_curves") if kind=="roc" else "03_precision_recall")

def confusion(df,save):
    models=B.NAMES;fig,axes=P.plt.subplots(3,4,figsize=(P.W2,6.6))
    for ax,n in zip(axes.ravel(),models):
        q=df[df.name.eq(n)][["tn","fp","fn","tp"]].sum()
        c=np.array([[q.tn,q.fp],[q.fn,q.tp]],float);cn=c/np.maximum(c.sum(1,keepdims=True),1)
        ax.imshow(cn,cmap="Greys",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):ax.text(j,i,f"{int(c[i,j])}\n{cn[i,j]:.1%}",ha="center",va="center",fontsize=6.5,color="white" if cn[i,j]>.58 else "black")
        ax.set_xticks([0,1],["Норма","Атака"],fontsize=6);ax.set_yticks([0,1],["Норма","Атака"],fontsize=6);ax.grid(False);P._panel(ax,P.MODEL_LABEL.get(n,n),fs=7.3)
    for ax in axes.ravel()[len(models):]:ax.axis("off")
    P._layout(fig);save(fig,"09_confusion_matrices")

def training(paths,save):
    hist=np.stack([pd.read_csv(p/"training.csv")[list(B.NEURAL)].to_numpy() for p in paths])
    fig,axes=P.plt.subplots(2,2,figsize=(P.W2,4.3))
    for i,(ax,n) in enumerate(zip(axes.ravel(),B.NEURAL)):
        a=hist[:,:,i];x=np.arange(1,a.shape[1]+1);mu=a.mean(0);sd=a.std(0,ddof=1)
        ax.plot(x,mu,color="black");ax.fill_between(x,np.maximum(1e-8,mu-sd),mu+sd,color="#aaaaaa",alpha=.6)
        ax.set_xlabel("Эпоха");ax.set_ylabel("Функция потерь");P._panel(ax,P.MODEL_LABEL.get(n,n))
    P._layout(fig);save(fig,"11_training_curves")

def cascade_plot(a,save):
    y=a["y_test"];at=np.asarray(a["attack_types"])
    fig,axes=P.plt.subplots(1,3,figsize=(P.W2,2.7))
    for ax,n in zip(axes,("Cascade-Stage1","Cascade-Stage2","Cascade")):
        s=a["model_scores"][n];lo,hi=np.percentile(s,[.5,99.5]);lo=min(lo,0);hi=max(hi,0)
        if hi<=lo:hi=lo+1e-8
        bins=np.linspace(lo,hi,45)
        for mask,lab,style in ((y==0,"Норма","-"),((y==1)&(at!="slave_compromise"),"Другие атаки","--"),(at=="slave_compromise","Компрометация",":")):
            ax.hist(s[mask],bins=bins,density=True,histtype="step",color="black",ls=style,label=lab)
        ax.axvline(0,color="#777777",ls="-.");ax.set_yscale("log");ax.set_xlabel("Запас относительно порога");P._panel(ax,P.MODEL_LABEL.get(n,n))
    axes[0].set_ylabel("Плотность");axes[0].legend(fontsize=6)
    P._layout(fig);save(fig,"14_cascade_analysis")

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    paths=[a.root/f"multiseed-run-{r}" for r in B.RUNS]
    df=pd.concat([pd.read_csv(p/"metrics.csv") for p in paths],ignore_index=True)
    ep=pd.concat([pd.read_csv(p/"episodes.csv") for p in paths],ignore_index=True)
    assert len(df)==len(B.RUNS)*len(B.ALL) and not df.duplicated(["seed","name"]).any()
    assert set(df.name)==set(B.ALL) and df.groupby("name").seed.nunique().eq(10).all()
    assert df.episodes.eq(56).all()
    seeds=[]
    for p,r in zip(paths,B.RUNS):
        v=json.loads((p/"selection.json").read_text());assert v["run"]==r
        seeds.extend(v["seeds"].values())
    assert len(seeds)==len(set(seeds))==len(B.RUNS)*len(B.PHASES)
    df.to_csv(out/"all_seed_metrics.csv",index=False);ep.to_csv(out/"all_seed_episodes.csv",index=False)
    cal=pd.concat([pd.read_csv(p/"calibration.csv").assign(run=r) for p,r in zip(paths,B.RUNS)],ignore_index=True)
    assert len(cal)==len(B.RUNS)*len(B.CAL_PHASES)*len(B.ALL)
    cal.to_csv(out/"all_calibration_metrics.csv",index=False)
    stats(df,out);sig=significance(df);sig.to_csv(out/"significance.csv",index=False)
    df[df.budget_ok.eq(0)].to_csv(out/"budget_failures.csv",index=False)
    P.apply_style();P.MAIN_ORDER=list(B.NAMES);P.MODEL_LABEL.update({"Hybrid HGB-KIE":"Гибрид HGB-КИЕ","HGB + KIE":"HGB + КИЕ",
       "HGB (no processor)":"HGB без ЦП","HGB (no peer)":"HGB без сверки"})
    P.MODEL_STYLE["Hybrid HGB-KIE"]=dict(c="#000000",ls=(0,(3,1,1,1)),m="*",h="**")
    P.METRIC_LABEL["episode_recall"]="Полнота по эпизодам"
    P.METRIC_LABEL["recall_at_1pct_fpr"]="Полнота по окнам при FPR = 1 %, %"
    save=P.Out(str(out/"plots"));files=[p/"scores.npz" for p in paths]
    mean_curves(files,save,"roc");mean_curves(files,save,"roc",True);mean_curves(files,save,"pr")
    avg=df.groupby("name",as_index=False).mean(numeric_only=True)
    P.fig04_attack_heatmap({"results_df":avg},save);P.fig05_summary_bars({"results_df":avg},save)
    imp=pd.concat([pd.read_csv(p/"importance.csv") for p in paths]).groupby("feature").importance.mean()
    P.ms_features=lambda:[k for k in imp.index if k.startswith(("kie_","reported_","norm_reported_","peer_","zone_"))]
    P.fig06_feature_importance(dict(feature_cols=list(imp.index),rf_importances=imp.to_numpy()),save)
    bars(df,save,["HGB + KIE","HGB (no processor)","HGB (no peer)","Hybrid HGB-KIE"],
         [("episode_recall","Полнота эпизодов, %",100),("compromise_recall","Компрометация, %",1)],"07_ablation")
    # Representative world is fixed in advance (run 1), not selected by results.
    with np.load(files[0],allow_pickle=False) as z:
        rep=dict(y_test=z["y"],attack_types=z["attack"],model_scores={n:z[f"score_{i}"] for i,n in enumerate(B.ALL)},
                 results_df=df[df.seed.eq(1)])
        dataset=pd.DataFrame(dict(attack_type=z["attack"],interval=z["t"],cu_delivered=z["kie_received"]))
    P.fig08_score_distributions(rep,save);confusion(df,save)
    P.fig10_compromise({"results_df":avg},save);training(paths,save)
    bars(df,save,["HGB + KIE","Hybrid HGB-KIE","Cascade-Stage2"],
        [("rec_truthful","Truthful, %",1),("rec_partial","Partial, %",1),("rec_adaptive","Adaptive, %",1)],"12_ensemble_specialization")
    # Dataset overview: current fields do not support the original feature contrast panel.
    # Use actual control-delivery, temporal and class statistics plus node role-free size per window.
    fig,ax=P.plt.subplots(2,2,figsize=(P.W2,4.8))
    counts=dataset.attack_type.value_counts();ax[0,0].bar(range(len(counts)),counts.values,color="#777777",edgecolor="black")
    ax[0,0].set_xticks(range(len(counts)),[P.ATTACK_SHORT.get(k,"Норма") for k in counts.index],rotation=20);ax[0,0].set_yscale("log");ax[0,0].set_ylabel("Число окон")
    for k in P.ATTACKS:
        v=dataset[dataset.attack_type.eq(k)].groupby("interval").size();ax[0,1].plot(v.index,v.values,label=P.ATTACK_SHORT[k])
    ax[0,1].set_xlabel("Интервал");ax[0,1].set_ylabel("Аномальные окна");ax[0,1].legend(fontsize=6)
    z=dataset.groupby("interval").size();ax[1,0].plot(z.index,z.values,color="black");ax[1,0].set_xlabel("Интервал");ax[1,0].set_ylabel("Контролируемые узлы")
    z=100*dataset.groupby("attack_type").cu_delivered.mean();ax[1,1].bar(range(len(z)),z.values,color="#777777",edgecolor="black");ax[1,1].set_xticks(range(len(z)),[P.ATTACK_SHORT.get(k,"Норма") for k in z.index],rotation=20);ax[1,1].set_ylabel("Получение КИЕ, %");ax[1,1].set_ylim(0,108)
    P._layout(fig);save(fig,"13_dataset_overview")
    cascade_plot(rep,save)
    P.fig15_multiseed_bars(df,save);P.fig16_seed_spread(df,save);P.fig17_wilcoxon(sig,save);P.fig18_attack_heatmap_multiseed(df,save)
    bars(df,save,list(B.NAMES),[("episode_recall","Полнота эпизодов, %",100),("raw_day","Первичные ложные тревоги/сут.",1)],"19_operational_metrics")
    bars(df,save,list(B.NAMES),[("notice_day","Ложные уведомления/сут.",1),("delay_s","Медианная задержка, с",1)],"20_alert_delay")
    P.export_latex(df,sig,str(out/"plots"))
    assert len(save.saved)==20,save.saved
    (out/"plot_manifest.json").write_text(json.dumps(dict(figures=save.saved,representative_run=1,
        note="01-03 mean curves across runs, 08/13/14 fixed first run; other plots aggregate all ten; 09 window confusion counts"),indent=2))
    print("PLOTS",save.saved,flush=True)
if __name__=="__main__":main()
