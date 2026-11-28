"""Publication-quality architecture ablation tables and figures."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from . import architecture_ablation as A
from . import expanded_multiseed as E
from . import plot_ss7_print as P

LABELS={A.FULL:"Гибрид HGB-КИЕ",A.FLAT:"Плоская",A.NOPEER:"Без сверки",A.LOCAL:"Локальный гибрид",
        A.NOPROC:"Локальный без ЦП",A.HGBLOCAL:"Локальный HGB",A.HGBFULL:"HGB + КИЕ"}
METRICS=("episode_recall","macro_recall","worst_class","f1","precision","window_recall","auc_roc","auc_pr","fpr",
         "raw_day","notice_day","delay_s","budget_ok","typed_recall","rec_sms_intercept","rec_location_track",
         "rec_signaling_dos","rec_irsf","rec_slave_compromise","rec_truthful","rec_partial","rec_adaptive")
PERCENT={"episode_recall","macro_recall","worst_class","window_recall","fpr","budget_ok","typed_recall"}
PAIRS=((A.FULL,A.FLAT),(A.FULL,A.NOPEER),(A.FULL,A.LOCAL),(A.LOCAL,A.NOPROC),(A.LOCAL,A.HGBLOCAL),(A.FULL,A.HGBFULL))

def stats(df):
    g=df.groupby("name")[list(METRICS)];mu=g.mean().reindex(A.NAMES);sd=g.std(ddof=1).reindex(A.NAMES);nn=g.count().reindex(A.NAMES)
    numeric=[];table=[]
    for n in A.NAMES:
        row={"model":n}
        for m in METRICS:
            a,b,k=mu.loc[n,m],sd.loc[n,m],int(nn.loc[n,m]);scale=100 if m in PERCENT else 1
            numeric.append(dict(model=n,metric=m,n=k,mean=a,sd=b))
            digits=4 if m in ("f1","precision","auc_roc","auc_pr","fpr") else 2
            row[m+(" (%)" if m in PERCENT or m.startswith("rec_") else "")]=f"{scale*a:.{digits}f} ± {scale*b:.{digits}f}" if k>1 else "—"
        table.append(row)
    return pd.DataFrame(numeric),pd.DataFrame(table)

def paired(df):
    rows=[]
    for met in ("episode_recall","f1","rec_slave_compromise","typed_recall","raw_day","notice_day"):
        z=df.pivot(index="seed",columns="name",values=met)
        rs=[]
        for a,b in PAIRS:
            d=(z[a]-z[b]).dropna().to_numpy();assert len(d)==10
            p=float(wilcoxon(d,alternative="two-sided",method="auto").pvalue) if np.any(d) else 1.
            boot=np.random.default_rng(65001).choice(d,(10000,len(d)),replace=True).mean(1)
            rs.append(dict(metric=met,a=a,b=b,n=len(d),mean_delta=d.mean(),sd_delta=d.std(ddof=1),
                ci_lo=np.quantile(boot,.025),ci_hi=np.quantile(boot,.975),p_raw=p,wins=int((d>0).sum()),ties=int((d==0).sum())))
        last=0.
        for i,r in enumerate(sorted(rs,key=lambda r:r["p_raw"])):
            last=max(last,min(1.,(len(rs)-i)*r["p_raw"]));r["p_holm"]=last
        rows.extend(rs)
    return pd.DataFrame(rows)

def plots(df,tr,pairs,out):
    P.apply_style();save=P.Out(str(out))
    def bar(ax,met,label,scale=1,limit=None):
        g=df.groupby("name")[met]
        y=np.array([g.mean()[n] for n in A.NAMES])*scale;s=np.array([g.std()[n] for n in A.NAMES])*scale
        ax.bar(range(len(y)),y,yerr=s,capsize=2,color=["#222222","#777777","#aaaaaa","#bfbfbf","#dfdfdf","#ffffff","#888888"],
               edgecolor="black",linewidth=.65,hatch=["","//","..","xx","\\\\","--","oo"])
        ax.set_xticks(range(len(y)),[LABELS[n] for n in A.NAMES],rotation=34,ha="right",fontsize=7)
        ax.set_ylabel(label)
        if limit is not None:ax.axhline(limit,color="black",ls="--",lw=.75)
    fig,ax=P.plt.subplots(1,2,figsize=(P.W2,4.0))
    bar(ax[0],"episode_recall","Полнота по эпизодам, %",100)
    bar(ax[1],"f1","F1-мера по окнам")
    P._layout(fig);save(fig,"24_architecture_ablation")
    fig,ax=P.plt.subplots(figsize=(P.W2,4.0))
    keys=["rec_sms_intercept","rec_location_track","rec_signaling_dos","rec_irsf","rec_slave_compromise","rec_truthful","rec_partial","rec_adaptive"]
    g=df.groupby("name")[keys];mu=g.mean().reindex(A.NAMES).to_numpy();sd=g.std().reindex(A.NAMES).to_numpy()
    im=ax.imshow(mu,cmap="Greys",vmin=0,vmax=100,aspect="auto")
    for i in range(len(A.NAMES)):
        for j in range(len(keys)):
            ax.text(j,i,f"{mu[i,j]:.1f}\n±{sd[i,j]:.1f}",ha="center",va="center",color="white" if mu[i,j]>62 else "black",fontsize=6.9)
    ax.set_xticks(range(len(keys)),["SMS","Геолокация","DoS","IRSF","Компр.","Truthful","Partial","Adaptive"],rotation=28,ha="right")
    ax.set_yticks(range(len(A.NAMES)),[LABELS[n] for n in A.NAMES]);ax.grid(False)
    fig.colorbar(im,ax=ax,label="Полнота, %",fraction=.04);P._layout(fig);save(fig,"25_architecture_attack_heatmap")
    fig,ax=P.plt.subplots(1,2,figsize=(P.W2,4.0))
    bar(ax[0],"raw_day","Первичные ложные тревоги/сут.",limit=20)
    bar(ax[1],"notice_day","Ложные уведомления/сут.",limit=2)
    P._layout(fig);save(fig,"26_architecture_false_alerts")
    fig,axes=P.plt.subplots(2,2,figsize=(P.W2,5.3))
    for ax,(m,label) in zip(axes.ravel(),[("wire_mb","КИЕ, МБ по звеньям/сут."),("max_kie_util_pct","Макс. загрузка звена КИЕ, %"),
            ("delivery","Доставка КИЕ, %"),("max_collector_reports","Макс. отчётов на сборщик/сут.")]):
        arches=["hier","flat"] if m=="delivery" else ["hier","flat","local"]
        q=tr.groupby("architecture")[m]
        ax.bar(range(len(arches)),[q.mean()[k] for k in arches],yerr=[q.std()[k] for k in arches],capsize=3,
            color=["#444444","#bbbbbb","#ffffff"][:len(arches)],edgecolor="black")
        ax.set_xticks(range(len(arches)),[{"hier":"Иерарх.","flat":"Плоская","local":"Локальная"}[k] for k in arches]);ax.set_ylabel(label)
    P._layout(fig);save(fig,"27_architecture_transport")
    fig,ax=P.plt.subplots(figsize=(P.W2*.9,3.8))
    q=pairs[pairs.metric.eq("episode_recall")].copy();y=np.arange(len(q))
    ax.errorbar(q.mean_delta*100,y,xerr=np.vstack([(q.mean_delta-q.ci_lo)*100,(q.ci_hi-q.mean_delta)*100]).clip(0),fmt="o",color="black",capsize=3)
    ax.axvline(0,color="#777777",ls="--");ax.set_yticks(y,[LABELS[a]+" − "+LABELS[b] for a,b in zip(q.a,q.b)],fontsize=7)
    ax.set_xlabel("Разность полноты, п. п. (95% ДИ)");ax.invert_yaxis()
    P._layout(fig);save(fig,"28_architecture_paired_differences")
    assert len(save.saved)==5

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--original",type=Path,required=True);a.add_argument("--transport",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    o=a.out;o.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(a.original/"all_seed_metrics.csv")
    ep0=pd.read_csv(a.original/"all_seed_episodes.csv")
    frames=[old[old.name.isin((A.FULL,A.HGBFULL))]]
    episodes=[ep0[ep0.model.isin((A.FULL,A.HGBFULL))]]
    for r in E.RUNS:
        for arm in A.ARMS+("no_peer",):
            p=a.root/f"ablation-eval-{r}-{arm}"
            frames.append(pd.read_csv(p/"metrics.csv"));episodes.append(pd.read_csv(p/"episodes.csv"))
    df=pd.concat(frames,ignore_index=True);ep=pd.concat(episodes,ignore_index=True)
    assert len(df)==70 and set(df.name)==set(A.NAMES) and not df.duplicated(["seed","name"]).any()
    assert df.groupby("name").seed.nunique().eq(10).all() and df.episodes.eq(56).all()
    assert len(ep)==70*56 and not ep.duplicated(["run","model","episode"]).any()
    keys=["run","seed","episode","attack","role","mode","severity"]
    ref=ep[ep.model.eq(A.FULL)][keys].sort_values(["run","episode"]).reset_index(drop=True)
    for n in A.NAMES:
        q=ep[ep.model.eq(n)][keys].sort_values(["run","episode"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(ref,q,check_dtype=False)
    assert all(int(s)==E.seed_for(int(r),"test") for r,s in zip(df.seed,df.test_seed))
    tr=pd.concat([pd.read_csv(p) for p in a.transport.rglob("transport-*-test.csv")],ignore_index=True)
    assert len(tr)==30 and tr.groupby("architecture").run.nunique().eq(10).all()
    assert tr.groupby("run").background_digest.nunique().eq(1).all()
    assert tr[tr.architecture.eq("local")].wire_mb.eq(0).all()
    num,tab=stats(df);sig=paired(df)
    tm=[c for c in tr.select_dtypes(include="number") if c not in ("seed","run")]
    ts=tr.groupby("architecture")[tm].agg(["mean","std"])
    ts.columns=["_".join(v) for v in ts.columns];ts=ts.reset_index()
    for name,q in (("all_seed_metrics",df),("all_seed_episodes",ep),("mean_std_numeric",num),("table_mean_std",tab),
                   ("significance",sig),("transport_per_run",tr),("transport_mean_std",ts)):
        q.to_csv(o/(name+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"architecture_ablation.xlsx",engine="openpyxl") as w:
        for name,q in (("Mean SD",tab),("Numeric",num),("All runs",df),("Paired",sig),("Transport",ts),("Transport runs",tr)):
            q.to_excel(w,sheet_name=name,index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes="B2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(45,max(14,max(len(str(c.value or "")) for c in col)+2))
    print("ARCHITECTURE_MEAN_STD\n",tab.to_string(index=False),flush=True)
    print("PAIRED\n",sig.to_string(index=False),flush=True)
    print("TRANSPORT\n",ts.to_string(index=False),flush=True)
    plots(df,tr,sig,o/"plots")
if __name__=="__main__":main()
