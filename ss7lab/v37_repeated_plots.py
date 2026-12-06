"""Publication package for ten V37 repetitions.

Uses the original repository plot_ss7_print module for print styling,
grayscale/hatching, heatmaps, layout and PNG/PDF/SVG export.
No historical benchmark scores are fabricated. Every figure is generated
from the ten independent completed evaluations.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,t
from . import plot_ss7_print as P
from . import v37_final_validation as F
from . import v37_repeated_validation as R

GROUPS=("known_all","control","combined","report_lag","report_counter_dropout")
ARMS=F.ARMS
TARGET=F.TARGET
LABEL={"known_all":"Все основные","control":"Контрольные","combined":"Комбинированные",
       "report_lag":"Запаздывание отчётов","report_counter_dropout":"Выпадение счётчиков",
       "full":"Полная V37","no_role_fixed":"Без ролевых (фикс.)","no_role_recal":"Без ролевых (кал.)",
       "standalone":"Без атаки","mixed":"Совместно с атакой",
       "sms_interception":"Перехват SMS","location_tracking":"Местоположение",
       "signalling_dos":"Сигнальная DoS","irsf":"IRSF","compromise":"Компрометация",
       "link_failure":"Отказ звена","processor_fault":"Сбой процессора",
       "worker_outage":"Отказ процесса","memory_leak":"Утечка памяти",
       "route_fault":"Маршрутизация","report_freeze":"Зависание отчётов",
       "service_config_fault":"Конфигурация"}
ATTACKS=tuple(F.D.ATTACKS)
FAULTS=tuple(F.D.FAULTS)
NOVEL=tuple(R.BASE_NOVEL)
STATS=("recall","precision","f1","fpr","attack_window_recall","technical_window_recall",
       "attack_episode_recall","compromise_episode_recall","fault_episode_recall",
       "typed_attack_episode_recall","typed_fault_episode_recall","correct_compromise_episode",
       "typed_attack_window_recall","typed_fault_window_recall","fault_only_as_attack_rate",
       "attack_only_as_fault_rate","fp_per_day","notice_per_day","worst_fpr",
       "fpr_upper975","world_fraction_above_target")
PERCENT=set(STATS)-{"f1","fp_per_day","notice_per_day"}
METRIC_LABEL={"recall":"Интервальная полнота","precision":"Precision","f1":"F1","fpr":"FPR узлов",
    "attack_window_recall":"Интервальная полнота атак","technical_window_recall":"Интервальная полнота сбоев",
    "attack_episode_recall":"Обнаружение эпизодов атак","compromise_episode_recall":"Обнаружение компрометаций",
    "fault_episode_recall":"Обнаружение эпизодов сбоев","typed_attack_episode_recall":"Правильный класс атаки",
    "typed_fault_episode_recall":"Правильная причина сбоя","correct_compromise_episode":"Правильный диагноз компрометации",
    "typed_attack_window_recall":"Интервалы с сигналом атаки","typed_fault_window_recall":"Интервалы с сигналом сбоя",
    "fault_only_as_attack_rate":"Сбой ошибочно назван атакой","attack_only_as_fault_rate":"Атака ошибочно названа сбоем",
    "fp_per_day":"Первичные ложные тревоги/сут.","notice_per_day":"Ложные уведомления/сут.",
    "worst_fpr":"Максимальный FPR","fpr_upper975":"Верхняя bootstrap-граница FPR",
    "world_fraction_above_target":"Доля реализаций с превышением FPR"}

def group_rows(rows,group):
    if group=="known_all":return [q for q in rows if q["kind"]=="known"]
    if group in F.V.CONDITIONS:return [q for q in rows if q["kind"]=="known" and q["condition"]==group]
    return [q for q in rows if q["kind"]==group]

def divide(a,b):
    return float(a/b) if b else np.nan

def cause_rows(rows,arm):
    result=[]
    for h in (*ATTACKS,*FAULTS,*NOVEL):
        v=[{k:n for k,n in q.items() if k!="cause"} for r in rows for q in r["arms"][arm]["by_cause"] if q["cause"]==h]
        if not v:continue
        z=F.total(v)
        if not z["total"]:continue
        result.append(dict(cause=h,**z,episode_recall=divide(z["generic"],z["total"]),
            correct_episode_recall=np.nan if h in NOVEL else divide(z["typed"],z["total"]),
            window_recall=divide(z["hit"],z["windows"]),
            correct_window_recall=np.nan if h in NOVEL else divide(z["correct"],z["windows"])))
    return result

def combined_risk(rows,arm):
    # Resample seed pairs together, not control/combined separately.
    by={}
    for w in rows:by.setdefault(w["seed"],[]).append(w["arms"][arm]["counts"])
    seeds=sorted(by);assert len(seeds)==66 and all(len(v)==2 for v in by.values())
    fp=np.array([sum(q["fp"] for q in by[s]) for s in seeds])
    nn=np.array([sum(q["normal"] for q in by[s]) for s in seeds])
    rng=np.random.default_rng(148401)
    ix=np.concatenate([rng.choice(np.arange(j,len(seeds),6),(10000,11),replace=True) for j in range(6)],axis=1)
    return float(np.quantile(fp[ix].sum(1)/nn[ix].sum(1),.975))

def read(root):
    main=[];causes=[];roles=[];novel=[];physical=[];wire=[];curve=[];worlds=[];manifest=[];within=[]
    all_seeds=set();hashes=set()
    for rep in R.REPETITIONS:
        path=root/f"rep-{rep}"
        meta=json.loads((path/"repetition.json").read_text())
        cal,test,nv,new=R.registry(rep)
        assert meta["repetition"]==rep and meta["cal"]==list(cal) and meta["test"]==list(test)
        assert meta["novel"]=={k:list(v) for k,v in nv.items()}
        assert meta["hours"]==4032 and meta["independent_hours"]==3744
        assert not all_seeds.intersection(new);all_seeds.update(new)
        z=json.loads((path/"evaluation.json").read_text());rr=z["worlds"]
        assert len(rr)==156 and all(w["repetition"]==rep and w["hours"]==24 for w in rr)
        expected={(s,c) for s in test for c in F.V.CONDITIONS}|{(s,"combined") for ss in nv.values() for s in ss}
        assert {(w["seed"],w["condition"]) for w in rr}==expected
        cuts=json.loads((path/"role-cut.json").read_text())
        assert cuts["cal"]==list(cal) and cuts["model_hash"]==meta["model_hash"]
        assert len({w["cut_hash"] for w in rr})==1 and all(w["model_hash"]==meta["model_hash"] for w in rr)
        hashes.add(meta["model_hash"])
        manifest.append(dict(repetition=rep,**{k:v for k,v in meta.items() if k not in ("repetition","cal","test","novel")},
                             cal_seeds=json.dumps(cal),test_seeds=json.dumps(test),novel_seeds=json.dumps(nv),
                             role_off_cut=cuts["off_cut"],role_cut_hash=rr[0]["cut_hash"]))
        within.extend(dict(repetition=rep,**q) for q in z["deltas"])
        for g in GROUPS:
            rows=group_rows(rr,g)
            assert len(rows)=={"known_all":132,"control":66,"combined":66,"report_lag":12,"report_counter_dropout":12}[g]
            arms=ARMS if g not in NOVEL else ("full",)
            e=F.total([w["edge"] for w in rows]);physical.append(dict(repetition=rep,group=g,**e,
                  recall=divide(e["tp"],e["tp"]+e["fn"]),fpr=divide(e["fp"],e["fp"]+e["tn"])))
            wire.append(dict(repetition=rep,group=g,worlds=len(rows),hours=24*len(rows),
                kie_MB_day=float(np.mean([w["wire"]["kie_bytes"] for w in rows]))/1e6,
                probe_MB_day=float(np.mean([w["wire"]["probe_bytes"] for w in rows]))/1e6))
            for a in arms:
                q=[w["arms"][a]["counts"] for w in rows];pool=F.total(q)
                v=F.ratios(pool);r=dict(repetition=rep,group=g,arm=a,hours=24*len(rows),worlds=len(rows),**pool,**v)
                rates=np.array([F.ratios(x)["fpr"] for x in q])
                r.update(fp_per_day=pool["fp"]/len(rows),notice_per_day=pool["normal_notices"]/len(rows),
                         worst_fpr=float(rates.max()),worlds_above_target=int((rates>TARGET).sum()),
                         world_fraction_above_target=float((rates>TARGET).mean()))
                if g=="known_all":r["fpr_upper975"]=combined_risk(rows,a)
                else:
                    ref=next(x for x in z["summary"] if x["group"]==g and x["arm"]==a)
                    assert ref["fp"]==pool["fp"] and ref["attack_hit"]==pool["attack_hit"]
                    r["fpr_upper975"]=ref["fpr_upper975"]
                cr=cause_rows(rows,a)
                for c in cr:causes.append(dict(repetition=rep,group=g,arm=a,**c))
                for label,kinds in (("typed_attack_episode_recall",ATTACKS),("typed_fault_episode_recall",FAULTS)):
                    cs=[c for c in cr if c["cause"] in kinds]
                    r[label]=divide(sum(c["typed"] for c in cs),sum(c["total"] for c in cs))
                c=next(c for c in cr if c["cause"]=="compromise")
                r["correct_compromise_episode"]=c["correct_episode_recall"]
                main.append(r)
                for role in F.V.V8.ROLES:
                    v=F.total([{k:n for k,n in q.items() if k!="role"} for w in rows for q in w["arms"][a]["by_role"] if q["role"]==role])
                    roles.append(dict(repetition=rep,group=g,arm=a,role=role,**v,
                        episode_recall=divide(v["generic"],v["total"]),correct_episode_recall=divide(v["typed"],v["total"]),
                        fpr=divide(v["fp"],v["normal"])))
                # Individual worlds stored once per condition/arm; not
                # counted twice in the independent-repetition summaries.
                if g!="known_all":
                    for w,q0 in zip(rows,q):worlds.append(dict(repetition=rep,group=g,arm=a,seed=w["seed"],
                        **q0,**F.ratios(q0)))
            if g in NOVEL:
                for stratum in ("standalone","mixed"):
                    v=F.total([{k:n for k,n in q.items() if k!="stratum"} for w in rows for q in w["novel_strata"] if q["stratum"]==stratum])
                    assert v["total"]==(96 if stratum=="standalone" else 48)
                    novel.append(dict(repetition=rep,group=g,stratum=stratum,**v,
                        recall=divide(v["detected"],v["total"]),undetermined_rate=divide(v["undetermined"],v["total"]),
                        known_fault_rate=divide(v["known_fault"],v["total"]),attack_label_rate=divide(v["attack_label"],v["total"]),
                        window_recall=divide(v["hit"],v["windows"])))
                cv=[c for c in causes if c["repetition"]==rep and c["group"]==g and c["cause"]==g]
                assert len(cv)==1 and sum(q["detected"] for q in novel if q["repetition"]==rep and q["group"]==g)==cv[0]["generic"]
            for a in ("full","no_role") if g not in NOVEL else ("full",):
                ss=[w["sweeps"][a] for w in rows]
                assert all(x["thresholds"]==R.GRID.tolist() for x in ss)
                tp=np.sum([x["tp"] for x in ss],axis=0);fp=np.sum([x["fp"] for x in ss],axis=0)
                pos=sum(x["positive"] for x in ss);nn=sum(x["normal"] for x in ss)
                assert np.all(np.diff(tp)<=0) and np.all(np.diff(fp)<=0)
                for i,k in enumerate(R.GRID):
                    curve.append(dict(repetition=rep,group=g,arm=a,threshold=k,tp=int(tp[i]),fp=int(fp[i]),
                        positive=pos,normal=nn,recall=divide(tp[i],pos),fpr=divide(fp[i],nn),
                        precision=divide(tp[i],tp[i]+fp[i])))
    assert len(all_seeds)==960 and len(hashes)==1
    return {k:pd.DataFrame(v) for k,v in dict(main=main,causes=causes,roles=roles,novel=novel,
        physical=physical,wire=wire,curves=curve,worlds=worlds,manifest=manifest,within_run_deltas=within).items()}

def stats(df,keys,metrics):
    rows=[]
    for key,q in df.groupby(keys,sort=False,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        for m in metrics:
            x=q[m].dropna().to_numpy(float)
            if not len(x):continue
            assert len(x)==10
            mu=x.mean();sd=x.std(ddof=1);margin=t.ppf(.975,9)*sd/math.sqrt(10)
            rows.append(dict(zip(keys,key))|dict(metric=m,n=10,mean=mu,sd=sd,ci95_low=mu-margin,ci95_high=mu+margin,
                minimum=x.min(),maximum=x.max()))
    return pd.DataFrame(rows)

def paired(df):
    out=[]
    metrics=("attack_episode_recall","fault_episode_recall","correct_compromise_episode",
             "typed_attack_episode_recall","typed_fault_episode_recall","fpr","f1")
    rng=np.random.default_rng(149001);ix=rng.integers(0,10,(10000,10))
    for group in ("known_all","control","combined"):
        q=df[df.group.eq(group)]
        for a in ARMS[1:]:
            for met in metrics:
                p=q.pivot(index="repetition",columns="arm",values=met).reindex(R.REPETITIONS)
                x=p.full.to_numpy();y=p[a].to_numpy();assert np.isfinite(x).all() and np.isfinite(y).all()
                z=x-y
                pv=float(wilcoxon(x,y,alternative="two-sided",method="auto").pvalue) if np.any(z) else 1.
                lo,hi=np.quantile(z[ix].mean(1),[.025,.975])
                out.append(dict(group=group,comparison=a,metric=met,n=10,mean_difference=z.mean(),sd_difference=z.std(ddof=1),
                    ci95_low=lo,ci95_high=hi,positive_runs=int((z>0).sum()),p=pv))
    # One family of 42 predeclared tests, conservative Holm adjustment.
    df=pd.DataFrame(out);idx=np.argsort(df.p.to_numpy())
    adj=np.maximum.accumulate((len(idx)-np.arange(len(idx)))*df.p.to_numpy()[idx])
    df["p_holm"]=0.;df.loc[df.index[idx],"p_holm"]=np.minimum(adj,1.)
    return df

def print_value(m,mu,sd):
    scale=100 if m in PERCENT else 1
    digits=5 if "fpr" in m else 4 if m=="f1" else 2
    return f"{scale*mu:.{digits}f} ± {scale*sd:.{digits}f}"

def display(tab,keys,metrics,percentage):
    rows=[]
    for key,q in tab.groupby(keys,sort=False):
        if not isinstance(key,tuple):key=(key,)
        row={k:LABEL.get(v,v) for k,v in zip(keys,key)}
        for m in metrics:
            z=q[q.metric.eq(m)]
            if z.empty:continue
            x=z.iloc[0];scale=100 if m in percentage else 1
            digits=6 if "fpr" in m else 4 if m=="f1" else 2
            label=METRIC_LABEL.get(m,m)+(", %" if scale==100 else "")
            row[label]=f"{scale*x['mean']:.{digits}f} ± {scale*x['sd']:.{digits}f}"
        rows.append(row)
    return pd.DataFrame(rows)

def tables(data,out):
    out.mkdir(parents=True,exist_ok=True)
    spec={
      "main":(["group","arm"],STATS,PERCENT),
      "causes":(["group","arm","cause"],("episode_recall","correct_episode_recall","window_recall","correct_window_recall"),{"episode_recall","correct_episode_recall","window_recall","correct_window_recall"}),
      "roles":(["group","arm","role"],("episode_recall","correct_episode_recall","fpr"),{"episode_recall","correct_episode_recall","fpr"}),
      "novel":(["group","stratum"],("recall","undetermined_rate","known_fault_rate","attack_label_rate","window_recall"),{"recall","undetermined_rate","known_fault_rate","attack_label_rate","window_recall"}),
      "physical":(["group"],("recall","fpr"),{"recall","fpr"}),
      "wire":(["group"],("kie_MB_day","probe_MB_day"),set())}
    numeric={};shown={}
    for key,(by,metrics,percent) in spec.items():
        numeric[key]=stats(data[key],by,metrics);shown[key]=display(numeric[key],by,metrics,percent)
        numeric[key].to_csv(out/f"{key}_mean_sd_numeric.csv",index=False)
        shown[key].to_csv(out/f"{key}_mean_sd.csv",index=False,encoding="utf-8-sig")
    for key,df in data.items():df.to_csv(out/f"{key}_all_runs.csv",index=False)
    sig=paired(data["main"]);sig.to_csv(out/"paired_repetition_tests.csv",index=False)
    with pd.ExcelWriter(out/"V37_tables_mean_sd.xlsx",engine="openpyxl") as writer:
        for key in spec:
            shown[key].to_excel(writer,sheet_name=key+"_mean_SD",index=False)
            numeric[key].to_excel(writer,sheet_name=key+"_numeric",index=False)
        for key in ("main","causes","roles","novel","physical","wire","manifest"):
            data[key].to_excel(writer,sheet_name=key+"_10_runs",index=False)
        sig.to_excel(writer,sheet_name="paired_tests",index=False)
        from openpyxl.styles import Font,PatternFill,Alignment
        for ws in writer.book.worksheets:
            ws.freeze_panes="B2";ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(name="Arial",bold=True,color="FFFFFF")
                cell.fill=PatternFill("solid",fgColor="404040")
                cell.alignment=Alignment(wrap_text=True,vertical="center")
            ws.row_dimensions[1].height=30
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=min(45,max(13,max(len(str(c.value or "")) for c in col)+2))
    # LaTeX source for core tables; escape literal underscores and percent.
    for key in ("main","causes","roles","novel","physical"):
        tab=shown[key]
        tab.to_latex(out/f"{key}_mean_sd.tex",index=False,escape=True)
    print("V37_TEN_MAIN",json.dumps(numeric["main"].to_dict(orient="records")),flush=True)
    print("V37_TEN_PAIRED",sig.to_json(orient="records"),flush=True)
    return numeric,sig

def plot(data,num,sig,out):
    P.apply_style();save=P.Out(str(out),P.FORMATS)
    plt=P.plt
    def finish(fig,name):
        P._layout(fig);save(fig,name)
    main=data["main"]
    def pick(df,**match):
        for k,v in match.items():df=df[df[k].eq(v)]
        return df
    def horizontal(ax,df,key,items,metrics,labels):
        y=np.arange(len(items));w=.72/len(metrics)
        for i,(met,lab) in enumerate(zip(metrics,labels)):
            q=df.groupby(key)[met]
            mu=q.mean().reindex(items).to_numpy()*100;sd=q.std(ddof=1).reindex(items).to_numpy()*100
            style=P.st(lab,i)
            ax.barh(y+(i-(len(metrics)-1)/2)*w,mu,height=w,xerr=sd,capsize=2,color=style["c"],hatch=style["h"],edgecolor="black",linewidth=.55,label=lab)
        ax.set_yticks(y,[LABEL.get(h,h) for h in items]);ax.invert_yaxis();ax.set_xlim(0,108);ax.set_xlabel("Полнота, %");ax.legend(loc="lower right")
    def bars(ax,df,key,items,met,ylabel,scale=100,target=None):
        q=df.groupby(key)[met]
        mu=q.mean().reindex(items).to_numpy()*scale;sd=q.std(ddof=1).reindex(items).to_numpy()*scale
        ax.bar(np.arange(len(items)),mu,yerr=sd,capsize=2,color=[P.st(v,i)["c"] for i,v in enumerate(items)],
               hatch=[P.st(v,i)["h"] for i,v in enumerate(items)],edgecolor="black",linewidth=.6)
        ax.set_xticks(np.arange(len(items)),[LABEL.get(v,v) for v in items],rotation=25,ha="right")
        ax.set_ylabel(ylabel)
        if target is not None:ax.axhline(target,color="black",ls="--",lw=1,label="Целевой FPR");ax.legend()
    q=pick(main,arm="full");known=pick(q,group="known_all")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.8))
    groups=GROUPS[:3]
    for a,m,l in zip(ax,("attack_episode_recall","fault_episode_recall"),("Эпизодная полнота атак, %","Эпизодная полнота сбоев, %")):
        bars(a,q,"group",groups,m,l);a.set_ylim(0,105)
    finish(fig,"01_episode_recall_mean_sd")
    for no,items,name in ((2,ATTACKS,"attacks"),(3,FAULTS,"faults")):
        fig,ax=plt.subplots(figsize=(P.W2,3.8 if no==2 else 4.5))
        horizontal(ax,pick(data["causes"],group="known_all",arm="full"),"cause",items,
                   ("episode_recall","correct_episode_recall"),("Обнаружение","Верная причина"))
        finish(fig,f"{no:02d}_{name}_per_class")
    fig,ax=plt.subplots(figsize=(P.W2,3.7))
    bars(ax,q,"group",GROUPS[1:],"fpr","FPR, %",target=100*TARGET)
    finish(fig,"04_fpr_mean_sd")
    fig,ax=plt.subplots(figsize=(P.W2,3.3))
    for i,g in enumerate(GROUPS):
        v=pick(q,group=g).sort_values("repetition");st=P.st(g,i)
        ax.plot(v.repetition,100*v.fpr,color=st["c"],ls=st["ls"],marker=st["m"],label=LABEL[g])
    ax.axhline(100*TARGET,ls="--",color="black",lw=.8);ax.set_xticks(R.REPETITIONS)
    ax.set(xlabel="Номер прогона",ylabel="FPR, %");ax.legend(ncol=2)
    finish(fig,"05_fpr_by_repetition")
    fig,ax=plt.subplots(1,3,figsize=(P.W2,3.7))
    v=pick(main,group="known_all")
    for a,m,l in zip(ax,("attack_episode_recall","fault_episode_recall","fpr"),
                    ("Обнаружение атак, %","Обнаружение сбоев, %","FPR, %")):
        bars(a,v,"arm",ARMS,m,l,target=100*TARGET if m=="fpr" else None)
        if m!="fpr":a.set_ylim(0,105)
    finish(fig,"06_role_ablation")
    fig,ax=plt.subplots(figsize=(P.W2,3.9))
    v=pick(data["roles"],group="known_all")
    y=np.arange(len(F.V.V8.ROLES));w=.25
    for i,a in enumerate(ARMS):
        q0=pick(v,arm=a).groupby("role").correct_episode_recall
        mu=q0.mean().reindex(F.V.V8.ROLES)*100;sd=q0.std().reindex(F.V.V8.ROLES)*100;st=P.st(a,i)
        ax.bar(y+(i-1)*w,mu,w,yerr=sd,capsize=2,color=st["c"],hatch=st["h"],edgecolor="black",label=LABEL[a])
    ax.set_xticks(y,F.V.V8.ROLES);ax.set_ylabel("Верная диагностика компрометации, %");ax.set_ylim(0,105);ax.legend()
    finish(fig,"07_compromise_by_role")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.5))
    for a,items in zip(ax,(("attack_episode_recall","fault_episode_recall","correct_compromise_episode"),("fpr",))):
        v=pick(sig,group="known_all");y=0;ys=[];labs=[]
        for m in items:
            for i,b in enumerate(ARMS[1:]):
                x=pick(v,metric=m,comparison=b).iloc[0];st=P.st(b,i)
                mu=100*x.mean_difference
                a.errorbar(mu,y,xerr=[[100*(x.mean_difference-x.ci95_low)],[100*(x.ci95_high-x.mean_difference)]],
                           fmt=st["m"],color=st["c"],capsize=3)
                ys.append(y);labs.append(METRIC_LABEL[m]+"\n"+LABEL[b]);y+=1
        a.axvline(0,color="black",lw=.8);a.set_yticks(ys,labs,fontsize=6);a.invert_yaxis();a.set_xlabel("Полная − абляция, п. п.")
    finish(fig,"08_paired_role_effects")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.7),sharex=True)
    for a,g in zip(ax,NOVEL):
        v=pick(data["novel"],group=g)
        horizontal(a,v,"stratum",("standalone","mixed"),("recall","undetermined_rate","known_fault_rate"),
                   ("Обнаружено","Не определено","Известный класс"))
        a.set_title(LABEL[g],fontsize=8)
    finish(fig,"09_novel_faults_by_stratum")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.7))
    for a,m,l in zip(ax,("recall","fpr"),("Полнота физ. звеньев, %","FPR физических звеньев, %")):
        bars(a,data["physical"],"group",GROUPS[1:],m,l)
        if m=="recall":a.set_ylim(0,105)
    finish(fig,"10_physical_edges")
    fig,ax=plt.subplots(figsize=(P.W1,2.7))
    c=known[["tn","fp","fn","tp"]].sum();mat=np.array([[c.tn,c.fp],[c.fn,c.tp]],float);mat=100*mat/mat.sum(axis=1,keepdims=True)
    im=P._heatmap(ax,mat,["Норма","Аномалия"],["Норма","Аномалия"],fmt="{:.4f}")
    ax.set(xlabel="Решение",ylabel="Истинное состояние")
    finish(fig,"11_confusion_matrix")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.6))
    for a,m,l in zip(ax,("fp_per_day","notice_per_day"),("Первичные ложные тревоги/сут.","Ложные уведомления/сут.")):
        bars(a,v if False else pick(main,group="known_all"),"arm",ARMS,m,l,scale=1)
    finish(fig,"12_operational_alerts")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.6))
    for a,m,l in zip(ax,("kie_MB_day","probe_MB_day"),("КИЕ, МБ/сут.","Диагностические пробы, МБ/сут.")):
        bars(a,data["wire"],"group",GROUPS[1:],m,l,scale=1)
    finish(fig,"13_transport_volume")
    c=pick(data["curves"],group="known_all")
    for name,xkey,xlab,ylab in (("14_gated_roc","fpr","FPR, %","Интервальная полнота, %"),
                                   ("15_gated_pr","recall","Интервальная полнота, %","Precision, %")):
        fig,ax=plt.subplots(figsize=(P.W2*.78,3.7))
        for i,a in enumerate(("full","no_role")):
            v=pick(c,arm=a).groupby("threshold")[["recall","precision","fpr"]].mean().sort_index(ascending=False)
            st=P.st(a,i);label="Полная V37" if a=="full" else "Без ролевых"
            y=v.recall if xkey=="fpr" else v.precision
            ax.plot(100*v[xkey],100*y,color=st["c"],ls=st["ls"],label=label)
        if xkey=="fpr":ax.axvline(100*TARGET,ls="--",color="black",lw=.8,label="Целевой FPR")
        ax.set(xlabel=xlab,ylabel=ylab);ax.legend()
        finish(fig,name)
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.4))
    for a,m,l in zip(ax,("attack_episode_recall","fault_episode_recall"),("Эпизодная полнота атак, %","Эпизодная полнота сбоев, %")):
        for i,b in enumerate(ARMS):
            v=pick(main,group="known_all",arm=b).sort_values("repetition");st=P.st(b,i)
            a.plot(v.repetition,100*v[m],color=st["c"],ls=st["ls"],marker=st["m"],label=LABEL[b])
        a.set_xticks(R.REPETITIONS);a.set(xlabel="Номер прогона",ylabel=l);a.legend(fontsize=6.3)
    finish(fig,"16_recall_by_repetition")
    fig,ax=plt.subplots(figsize=(P.W2,5.3))
    v=pick(data["causes"],arm="full")
    rows=[]
    for h in (*ATTACKS,*FAULTS):
        row=[]
        for g in ("control","combined"):
            q0=pick(v,group=g,cause=h)
            row.extend([100*q0.episode_recall.mean(),100*q0.correct_episode_recall.mean()])
        rows.append(row)
    im=P._heatmap(ax,np.array(rows),[LABEL[h] for h in (*ATTACKS,*FAULTS)],["Контр.\nОбнаруж.","Контр.\nДиагноз","Комб.\nОбнаруж.","Комб.\nДиагноз"])
    fig.colorbar(im,ax=ax,fraction=.04,pad=.02,label="Полнота, %")
    finish(fig,"17_cause_heatmap")
    fig,ax=plt.subplots(1,2,figsize=(P.W2,3.6))
    bars(ax[0],q,"group",GROUPS[1:],"fpr_upper975","Верхняя граница FPR, %",target=100*TARGET)
    bars(ax[1],q,"group",GROUPS[1:],"world_fraction_above_target","Реализаций выше целевого FPR, %")
    finish(fig,"18_fpr_risk")
    assert len(save.saved)==18
    return save.saved

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data=read(a.input);num,sig=tables(data,a.out/"tables");figs=plot(data,num,sig,a.out/"plots")
    (a.out/"plot_manifest.json").write_text(json.dumps(dict(figures=figs,formats=P.FORMATS,dpi=P.DPI,
        repetitions=10,simulation_hours=40320,independent_hours=37440,plot_source="ss7lab/plot_ss7_print.py",
        error_bars="sample SD across ten independent repetitions",
        curves="mean operating points at identical final-score thresholds with the provisional gate fixed; not unrestricted ROC or AUC"),indent=2))
    (a.out/"README.txt").write_text(
        "V37: 10 независимых повторений по 4032 ч; независимое тестирование 3744 ч на прогон.\n"
        "Веса заморожены. Среднее и выборочное СКО рассчитаны по десяти полным прогонам.\n"
        "95% ДИ среднего: t-интервал, n=10; парные различия: bootstrap по прогонам, 10000 повторений.\n"
        "FPR узлов и физических звеньев имеют разные знаменатели. ROC/PR — только пороги окончательного фильтра при фиксированной предварительной тревоге.\n"
        "Новые отказы: отдельно без атаки и совместно с атакой; сигнал известного класса не означает верную диагностику нового механизма.\n"
        "Фигуры: печатный стиль исходного plot_ss7_print.py, PNG 600 dpi, PDF, SVG.\n",encoding="utf-8")
    print("V37_TEN_PLOTS",figs,flush=True)
if __name__=="__main__":main()
