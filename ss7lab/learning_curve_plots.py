"""Publication learning curves using the original SS7 print plotting module."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from . import plot_ss7_print as P
from . import learning_curve_experiment as L
from . import expanded_multiseed as E

def aggregate(root,endpoint,out):
    frames=[]
    for run in E.RUNS:
        for size in L.SIZES[:-1]:
            q=pd.read_csv(root/f"lc-eval-{run}-{size}"/"metrics.csv")
            assert set(q.name)==set(L.NAMES) and len(q)==len(L.NAMES)
            assert q.seed.eq(run).all() and q.train_worlds.eq(size).all()
            assert q.test_seed.eq(E.seed_for(run,"test")).all()
            frames.append(q)
    end=pd.read_csv(endpoint/"all_seed_metrics.csv")
    end=end[end.name.isin(L.NAMES)].copy()
    assert len(end)==len(E.RUNS)*len(L.NAMES)
    assert all(int(s)==E.seed_for(int(r),"test") for r,s in zip(end.seed,end.test_seed))
    end["train_worlds"]=8;end["train_hours"]=192
    # Row counts are not present in the archived endpoint summary.
    end["train_rows"]=np.nan
    df=pd.concat(frames+[end],ignore_index=True)
    assert len(df)==200 and not df.duplicated(["seed","name","train_worlds"]).any()
    assert df.groupby(["name","train_worlds"]).seed.nunique().eq(10).all()
    df.to_csv(out/"learning_curve_all_runs.csv",index=False)
    mets=["episode_recall","macro_recall","f1","auc_roc","auc_pr","fpr","raw_day","notice_day","budget_ok","compromise_recall"]
    z=df.groupby(["name","train_worlds","train_hours"])[mets].agg(["mean","std"])
    z.columns=["_".join(v) for v in z.columns];z=z.reset_index()
    z.to_csv(out/"learning_curve_mean_std.csv",index=False)
    tab=z[["name","train_worlds","train_hours"]].copy()
    for m in mets:
        scale=100 if m in ("episode_recall","macro_recall","fpr","budget_ok") else 1
        tab[m]=[f"{a*scale:.4f} ± {b*scale:.4f}" for a,b in zip(z[m+"_mean"],z[m+"_std"])]
    tab.to_csv(out/"learning_curve_table.csv",index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(out/"learning_curve.xlsx",engine="openpyxl") as w:
        tab.to_excel(w,sheet_name="Mean SD",index=False);z.to_excel(w,sheet_name="Numeric",index=False);df.to_excel(w,sheet_name="All runs",index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes="D2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(36,max(14,max(len(str(c.value or "")) for c in col)+2))
    print("LEARNING_CURVE\n",z[["name","train_worlds","episode_recall_mean","episode_recall_std","f1_mean","f1_std","raw_day_mean","budget_ok_mean"]].to_string(index=False),flush=True)
    return z

def plot(z,out):
    P.apply_style()
    P.MODEL_LABEL.update({"Hybrid HGB-KIE":"Гибрид HGB-КИЕ","HGB + KIE":"HGB + КИЕ","HGB (no peer)":"HGB без сверки"})
    P.MODEL_STYLE.update({"Hybrid HGB-KIE":dict(c="#000000",ls="-",m="*",h="**"),"HGB + KIE":dict(c="#555555",ls="--",m="s",h="//"),
        "HGB (no peer)":dict(c="#888888",ls="-.",m="^",h=".."),"Cascade":dict(c="#333333",ls=":",m="D",h="xx"),
        "Random Forest":dict(c="#777777",ls=(0,(5,2)),m="o",h="||")})
    save=P.Out(str(out))
    def panel(ax,met,label,scale,upper=None,limit=None):
        for i,n in enumerate(L.NAMES):
            d=z[z.name.eq(n)].sort_values("train_hours");x=d.train_hours.to_numpy()
            y=d[met+"_mean"].to_numpy()*scale;sd=d[met+"_std"].to_numpy()*scale;k=P.st(n,i)
            # Dodge error bars slightly, but retain the exact x coordinates of means.
            ax.plot(x,y,color=k["c"],ls=k["ls"],marker=k["m"],lw=1.5 if n=="Hybrid HGB-KIE" else 1.,label=P.MODEL_LABEL[n])
            lo=np.minimum(sd,y);hi=sd if upper is None else np.minimum(sd,np.maximum(0,upper-y))
            ax.errorbar(x+(i-2)*.7,y,yerr=np.vstack([lo,hi]),fmt="none",ecolor=k["c"],elinewidth=.65,capsize=2,alpha=.85)
        ax.set_xticks([48,96,144,192]);ax.set_xlim(39,201)
        ax.set_xlabel("Обучающее модельное время, ч");ax.set_ylabel(label)
        if upper is not None:ax.set_ylim(0,upper*1.04)
        if limit is not None:ax.axhline(limit,color="#999999",ls="--",lw=.8)
    fig,ax=P.plt.subplots(figsize=(P.W2*.82,3.8))
    panel(ax,"episode_recall","Полнота по эпизодам, %",100,100,90)
    ax.legend(loc="lower right",fontsize=7)
    save(fig,"21_learning_curve_recall")
    fig,ax=P.plt.subplots(figsize=(P.W2*.82,3.8))
    panel(ax,"f1","F1-мера по окнам",1,1)
    ax.legend(loc="lower right",fontsize=7)
    save(fig,"22_learning_curve_f1")
    fig,axes=P.plt.subplots(1,2,figsize=(P.W2,3.2))
    panel(axes[0],"raw_day","Первичные ложные тревоги/сут.",1,limit=20)
    panel(axes[1],"budget_ok","Соблюдение бюджета, %",100,100)
    P._panel_tag(axes[0],"(а)");P._panel_tag(axes[1],"(б)")
    axes[0].legend(loc="upper right",fontsize=6)
    P._layout(fig);save(fig,"23_learning_curve_operational")

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True)
    a.add_argument("--endpoint",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    plot(aggregate(a.root,a.endpoint,a.out),a.out)
if __name__=="__main__":main()
