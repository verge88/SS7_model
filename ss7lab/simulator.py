"""Synthetic workload scenarios, separate ground truth and observation."""
from dataclasses import dataclass,asdict
from collections import Counter,defaultdict
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .network import Topology,Engine,OPS,DT
from .monitor import Hierarchy,observe,measured,summarize_flows
from .flow_history import FlowHistory
from .link_observation import link_snapshot

CLASSES=("sms_interception","location_tracking","signalling_dos","irsf","compromise")
@dataclass(frozen=True)
class Episode:
    id:int
    kind:str
    node:int
    start:int
    stop:int
    severity:float
    mode:str=""

def schedule(topo,rng,windows,placement_fallback=None):
    eps=[];occupied=defaultdict(list)
    def place(kind,n,severity,mode=""):
        length=int(rng.integers(25,65))
        for _ in range(1000):
            s=int(rng.integers(80,windows-length-5))
            if all(s+length+2<=a or s>=b+2 for a,b in occupied[n]):
                occupied[n].append((s,s+length));eps.append(Episode(len(eps),kind,n,s,s+length,severity,mode));return
        # Opt-in only: exhaust legal slots on the same role before failing.
        # Keep duration, severity, kind and reporting mode unchanged.
        if placement_fallback is not None:
            options=[]
            for candidate in sorted(topo.monitored):
                if topo.nodes[candidate].role!=topo.nodes[n].role:continue
                for start in range(80,windows-length-5):
                    if all(start+length+2<=a or start>=b+2 for a,b in occupied[candidate]):
                        options.append((candidate,start))
            if options:
                target,s=options[int(rng.integers(len(options)))]
                placement_fallback.append(dict(episode=len(eps),kind=kind,
                    original_node=n,chosen_node=target,start=s,length=length))
                occupied[target].append((s,s+length))
                eps.append(Episode(len(eps),kind,target,s,s+length,severity,mode))
                return
        raise RuntimeError("episode placement")
    for kind in CLASSES[:-1]:
        for _ in range(8):
            n=int(rng.choice([x for x in topo.ends if topo.nodes[x].role=="SP"]))
            place(kind,n,float(rng.uniform(.3,1.5)))
    for role in ("SP","STP","SCP","IGW"):
        for mode in ("truthful","partial","adaptive"):
            for _ in range(2):
                n=int(rng.choice([x for x in topo.monitored if topo.nodes[x].role==role]))
                place("compromise",n,float(rng.choice([.08,.2,.6,1.2])),mode)
    for _ in range(24):
        n=int(rng.choice(topo.monitored))
        place(str(rng.choice(["campaign","maintenance","burst","link_failure"])),n,float(rng.uniform(.4,2.0)))
    return eps

def claimed_report(c,ep,rng):
    # Synthetic observation degradation, not a practical evasion algorithm.
    if ep is None or ep.kind!="compromise" or ep.mode=="truthful":return c.copy()
    fraction=.72 if ep.mode=="partial" else float(rng.uniform(.65,.97))
    return Counter({k:int(round(v*fraction)) for k,v in c.items()})

def simulate(seed,hours=24,attack=True,profile="legacy",flow_history=False,replay=False,without_truthful=False,edge_context=False,stage=False,exposure=False,episode_exposure=False,link_observation=False,node_processing=False,processing_telemetry=False,holding_sampler=None,processor_extra_scale=1.,benign_processor_noise=False,calibration_audit=False,technical_faults=False,independent_health=False,worker_faults=False,memory_faults=False,route_faults=False,memory_lifecycle=False,memory_lifetime_profile="standard",report_freeze=False,report_freeze_mode="full",service_policy=False,service_policy_faults=False,report_mixed=False):
    assert memory_lifecycle or memory_lifetime_profile=="standard"
    assert not without_truthful or replay
    assert not exposure or replay
    assert not episode_exposure or replay
    assert profile in ("legacy","moderate","busy","peak")
    context=profile!="legacy"
    scale={"legacy":1,"moderate":4,"busy":8,"peak":12}[profile]
    topo=Topology(seed);e=Engine(topo,seed+100000);h=Hierarchy(e,seed)
    topo.context_enabled=context;e.flow_observation=context
    topo.edge_context_enabled=edge_context
    assert not processing_telemetry or node_processing
    topo.processing_telemetry_enabled=processing_telemetry
    assert not stage or context
    topo.stage_enabled=stage;e.stage_observation=stage
    e.exposure_enabled=exposure;exposure_rows=[]
    e.episode_exposure_enabled=episode_exposure;episode_exposure_rows=[]
    links=sorted(topo.links);link_rows=[]
    assert not flow_history or context
    topo.flow_history_enabled=flow_history
    histories={n:FlowHistory() for n in topo.monitored} if flow_history else {}
    if context:e.holding_rng=np.random.default_rng(seed+500000)
    if holding_sampler is not None:e.holding_sampler=holding_sampler
    if calibration_audit:e.holding_draws=[]
    e.processor_extra_scale=float(processor_extra_scale)
    proc_rng=np.random.default_rng(seed+920000)
    hourly=[];prev_bits={}
    rng=np.random.default_rng(seed+200000);traffic=np.random.default_rng(seed+300000)
    reports=np.random.default_rng(seed+400000)
    windows=int(hours*3600/DT);assert windows>=240
    placements=[] if technical_faults else None
    eps=schedule(topo,rng,windows,placement_fallback=placements)
    if not attack:eps=[x for x in eps if x.kind not in CLASSES]
    faults=[]
    if technical_faults:
        assert node_processing and processing_telemetry and not without_truthful
        from .fault_scenarios import fault_schedule
        faults=fault_schedule(topo,eps,windows,seed,Episode)
    if worker_faults:
        assert technical_faults and independent_health
        from .worker_faults import extend_schedule
        faults=extend_schedule(topo,eps,faults,windows,seed,Episode)
    if memory_faults:
        assert worker_faults and technical_faults and independent_health
        from .memory_faults import extend_memory_schedule,MemoryPool
        faults=extend_memory_schedule(topo,eps,faults,windows,seed,Episode)
        e.memory_pool=MemoryPool(e,seed,lifecycle=memory_lifecycle,lifetime_profile=memory_lifetime_profile)
    if route_faults:
        assert memory_faults and independent_health
        from .route_faults import extend_route_schedule,RouteTable
        faults=extend_route_schedule(topo,eps,faults,windows,seed,Episode)
        e.route_table=RouteTable(e,seed)
    assert report_freeze_mode in ("full","partial","intermittent")
    assert report_freeze or report_freeze_mode=="full"
    assert report_freeze or not report_mixed
    report_cache=None
    if report_freeze:
        assert route_faults and replay
        from .report_fault import extend_report_schedule,ReportCache
        faults=extend_report_schedule(topo,eps,faults,windows,seed,Episode,mode=report_freeze_mode,mixed=report_mixed)
        report_cache=ReportCache()
    assert service_policy or not service_policy_faults
    if service_policy:
        assert route_faults and independent_health and replay
        from .service_policy import ServicePolicy,extend_policy_schedule
        if service_policy_faults:
            faults=extend_policy_schedule(topo,eps,faults,windows,seed,Episode)
        e.service_policy=ServicePolicy(e,seed)
    observer=None
    if independent_health:
        assert technical_faults
        from .fault_observations import HealthObserver
        observer=HealthObserver(e,seed,worker_watchdog=worker_faults)
    fault_active=defaultdict(list)
    for x in faults:
        for w in range(x.start,x.stop):fault_active[w].append(x)
    # Keep schedule and ground truth for matching only; suppress injection and
    # label in observation rows of the counterfactual branch.
    suppressed={x.id for x in eps if without_truthful and x.kind=="compromise" and x.mode=="truthful"}
    active=defaultdict(list)
    for x in eps:
        for w in range(x.start,x.stop):active[w].append(x)
    sources=[n for n in topo.ends if topo.nodes[n].role=="SP"]+topo.external
    sp=[n for n in topo.ends if topo.nodes[n].role=="SP"]
    scp=[n for n in topo.ends if topo.nodes[n].role=="SCP"]
    rate={n:float(traffic.uniform(12,40)) for n in sources}
    state={n:0. for n in sources};rows=[];attempts=Counter();supported=Counter()
    mix_rng=np.random.default_rng(seed+800000);mix={n:mix_rng.dirichlet(np.array([.48,.24,.18,.04,.06])*80) for n in sources}
    digest=hashlib.sha256()
    def submit(w,a,b,op,num,route_choice=None,source_rng=None,audit=None,background=False):
        # Fixed small batches. Distinct times; no attack flags in transport.
        while num>0:
            n=min(num,4*scale);num-=n
            rr=traffic if source_rng is None else source_rng
            when=w*DT+float(rr.uniform(.05,DT-.1));choice=int(rr.integers(2)) if route_choice is None else route_choice
            if replay and background:digest.update(repr((when,a,b,op,n,choice)).encode())
            e.at(when,e.transaction,a,b,op,n,choice,audit)
    def workload(w):
        if benign_processor_noise:
            # Uncalibrated independent background-work sensitivity; no labels.
            e.processor_background={n:float(.00012*proc_rng.lognormal(-.5,.9)+(0.0015 if proc_rng.random()<.03 else 0.)) for n in topo.monitored}
        incidents=active[w];by={x.node:x for x in incidents}
        if e.memory_pool is not None:e.memory_pool.begin(w,fault_active[w])
        if e.route_table is not None:e.route_table.begin(w,incidents,fault_active[w])
        if e.service_policy is not None:
            e.service_policy.begin(w,incidents,fault_active[w])
            e.at(w*DT+27.75,e.service_policy.snapshot,w)
        # Optional v0.27 surrogate: compromise causes node-local processing
        # capacity loss independent of report honesty. Attack counts, targets,
        # severities, routes and report-masking modes are otherwise unchanged.
        e.processor_stress={x.node:x.severity for x in incidents
                            if node_processing and x.kind=="compromise" and x.id not in suppressed}
        failed=set()
        for x in incidents:
            if x.kind=="link_failure":
                p=min(topo.adj[x.node]);failed.update(((x.node,p),(p,x.node)))
        for x in fault_active[w]:
            if x.kind=="processor_fault":
                # Identical physical mechanism to compromise, not a class-specific signature.
                e.processor_stress[x.node]=max(e.processor_stress.get(x.node,0.),x.severity)
            elif x.kind=="link_failure":
                p=min(topo.adj[x.node]);failed.update(((x.node,p),(p,x.node)))
        e.failed=frozenset(failed)
        if worker_faults:
            from .worker_faults import blocked_windows
            e.worker_blocked=blocked_windows(w,incidents,fault_active[w],seed)
        day=.65+.35*math.cos(2*math.pi*(w*DT/86400-.58))
        for a in sources:
            state[a]=.88*state[a]+float(traffic.normal(0,.12))
            count=rate[a]*day*math.exp(state[a])*scale
            ep=by.get(a)
            if ep and ep.kind in ("campaign","burst","maintenance"):
                count*= .25 if ep.kind=="maintenance" else 1+ep.severity
            # All service classes occur in benign traffic, including location.
            probs=mix[a] if context else (.48,.24,.18,.04,.06)
            if context and ep and ep.kind in ("campaign","burst"):
                probs=np.asarray(probs)*mix_rng.lognormal(0,.45,5);probs=probs/probs.sum()
            for op,p in zip(("voice","sms","mobility","location","other"),probs):
                dest=[z for z in (sp+topo.external if op=="voice" else scp) if z!=a]
                if not context:
                    b=int(traffic.choice(dest));num=int(traffic.poisson(count*p));submit(w,a,b,op,num,background=True)
                else:
                    # Multiple lawful destinations per service and interval,
                    # with variable traffic concentration and ordinary bursts.
                    q=min(len(dest),int(mix_rng.integers(1,4)))
                    bs=mix_rng.choice(dest,q,replace=False)
                    amounts=mix_rng.multinomial(int(traffic.poisson(count*p)),mix_rng.dirichlet(np.ones(q)*1.5))
                    for b,num in zip(bs,amounts):submit(w,a,int(b),op,int(num),background=True)
        for x in incidents:
            if x.kind not in CLASSES or x.id in suppressed:continue
            sr=np.random.default_rng(np.random.SeedSequence([seed,900,w,x.id])) if replay else traffic
            # Defensive workload surrogates: no real SS7 exploit sequences,
            # identifiers, routing addresses, or protocol attack payloads.
            candidates=[]
            for a in sources:
                for b in sp+scp+topo.external:
                    if a==b:continue
                    # Keep ordinary traffic endpoint semantics. Fraud surrogate
                    # is an international voice load, not a real fraud procedure.
                    if x.kind=="irsf" and not (a in topo.external or b in topo.external):continue
                    if x.kind in ("sms_interception","location_tracking") and b not in scp:continue
                    for choice in (0,1):
                        if x.node in topo.path(a,b,e.failed,choice):
                            candidates.append((a,b,choice))
            attempts[x.kind]+=1
            if not candidates:continue
            supported[x.kind]+=1
            a,b,choice=candidates[int(sr.integers(len(candidates)))]
            op={"sms_interception":"sms","location_tracking":"location","irsf":"voice","signalling_dos":"other"}.get(x.kind,str(sr.choice(("voice","sms","mobility","location","other"))))
            multiplier=70 if x.kind=="signalling_dos" else 18
            num=int(sr.poisson(multiplier*x.severity*scale))
            if replay:e.audit[x.id]["offered"]+=num
            submit(w,a,b,op,num,choice,sr,(x.id,x.node) if replay else None)

    for w in range(windows+1):
        if w<windows:
            workload(w)
            if observer is not None:observer.schedule(w)
        if w>0:
            epoch=w-1;labels={x.node:x for x in active[epoch] if x.kind in CLASSES and x.id not in suppressed}
            claimed={}
            if observer is not None:observer.close(epoch,fault_active[epoch])
            for n in topo.monitored:
                c=measured(e.stats[epoch,n],np.random.default_rng(np.random.SeedSequence([seed,600,epoch,n])))
                if context:
                    # Observe flow counts independently and apply the same report
                    # distortion to all raw counts before computing summaries.
                    flow=measured(e.flow[epoch,n],np.random.default_rng(np.random.SeedSequence([seed,601,epoch,n])))
                    ep=labels.get(n);frac=1.
                    if ep is not None and ep.kind=="compromise" and ep.mode!="truthful":
                        frac=.72 if ep.mode=="partial" else float(reports.uniform(.65,.97))
                        c=Counter({k:int(round(v*frac)) for k,v in c.items()})
                        flow=Counter({k:int(round(v*frac)) for k,v in flow.items()})
                    c.update(summarize_flows(topo,flow))
                    if stage:
                        stage_counts=measured(e.stage_stats[epoch,n],np.random.default_rng(np.random.SeedSequence([seed,602,epoch,n])))
                        c.update({k:int(round(v*frac)) for k,v in stage_counts.items()})
                    if flow_history:c.update(histories[n].push(epoch,flow))
                    claimed[n]=c
                else:claimed[n]=claimed_report(c,labels.get(n),reports)
            if report_cache is not None:
                frozen={x.node for x in fault_active[epoch] if x.kind=="report_freeze"
                        and (report_freeze_mode!="intermittent" or (epoch-x.start)%2==0)}
                claimed=report_cache.publish(claimed,frozen,partial=report_freeze_mode=="partial")
            h.poll(epoch,claimed)
        e.run((w+1)*DT)
        if calibration_audit and (w+1)%120==0:
            for k,(cap,_) in topo.links.items():
                if topo.nodes[k[0]].role=="SP" and topo.nodes[k[1]].role=="STP" or topo.nodes[k[1]].role=="SP" and topo.nodes[k[0]].role=="STP":
                    bits=e.bits[k,"data"];hourly.append((w//120,k[0],k[1],(bits-prev_bits.get(k,0))/(cap*3600)));prev_bits[k]=bits
        if w>0:
            fault_labels={x.node:x for x in fault_active[epoch]}
            for row in observe(h,epoch):
                n=row["nid"];x=labels.get(n)
                row.update(seed=seed,t=epoch,episode=x.id if x else -1,attack=x.kind if x else "normal",
                           mode=x.mode if x else "",severity=x.severity if x else 0.)
                if technical_faults:
                    fault=fault_labels.get(n)
                    row.update(fault=fault.kind if fault else "none",fault_episode=fault.id if fault else -1)
                if observer is not None:row.update(observer.features(n))
                rows.append(row)
                if exposure:
                    exposure_rows.append((n,epoch,int(e.exposure.pop((epoch,n),0))))
            if link_observation:link_rows.append(link_snapshot(topo,h.fresh,links))
            if episode_exposure:
                episode_exposure_rows.extend((eid,n,epoch,int(v)) for (eid,n),v in e.episode_exposure.pop(epoch,{}).items() if n in topo.monitored)
            # One epoch is final after its end; no future leakage in observations.
            for n in topo.nodes:
                e.stats.pop((epoch,n),None);e.tap.pop((epoch,n),None);e.flow.pop((epoch,n),None);e.stage_stats.pop((epoch,n),None);e.exposure.pop((epoch,n),None)
    df=pd.DataFrame(rows).sort_values(["nid","t"]).reset_index(drop=True)
    assert not df.duplicated(["nid","t"]).any()
    for x in eps:
        if x.kind in CLASSES and x.id not in suppressed:assert (df.episode==x.id).sum()==x.stop-x.start
    metrics={"seed":seed,"hours":hours,"profile":profile,"flow_history":flow_history,"traffic_scale":scale,"stage_enabled":stage,"node_processing":node_processing,"processing_telemetry":processing_telemetry,"polls":h.issued,"received":h.received,
             "management_bytes":h.management_bytes,"scenario_windows":dict(attempts),"supported_windows":dict(supported),"drops":dict(e.drops),"sent_hops":dict(e.sent),
             "kie_wire_bytes":sum(v for (k,c),v in e.bits.items() if c=="kie")/8,
             "max_kie_util":max((e.bits[k,"kie"]/(cap*(windows+1)*DT) for k,(cap,p) in topo.links.items()),default=0),
             "max_total_util":max((sum(e.bits[k,c] for c in ("kie","data"))/(cap*(windows+1)*DT) for k,(cap,p) in topo.links.items()),default=0)}
    if calibration_audit:
        metrics["holding_draws"]=e.holding_draws
        metrics["hourly_access_util"]=hourly
    if replay:
        metrics["background_digest"]=digest.hexdigest()
        metrics["suppressed"]=sorted(suppressed)
        metrics["adjacency"]={str(n):sorted(p for p in topo.adj[n] if p in topo.monitored) for n in topo.monitored}
        metrics["audit"]={str(x.id):dict(e.audit[x.id]) for x in eps if x.kind in CLASSES}
    if exposure:metrics["exposure_rows"]=exposure_rows
    if episode_exposure:metrics["episode_exposure_rows"]=episode_exposure_rows
    if link_observation:metrics["link_reports"]=(np.asarray(links,np.int32),np.asarray(link_rows,np.float32))
    if technical_faults:
        metrics["fault_episodes"]=[asdict(x) for x in faults]
        metrics["placement_fallbacks"]=placements
        for x in faults:assert (df.fault_episode==x.id).sum()==x.stop-x.start
    if observer is not None:
        metrics["health_edges"]=observer.edge_rows
        metrics["probe_wire_bytes"]=sum(v for (k,c),v in e.bits.items() if c=="probe")/8
        metrics["probe_max_util"]=max((e.bits[k,"probe"]/(cap*(windows+1)*DT) for k,(cap,p) in topo.links.items()),default=0)
        metrics["max_total_util_including_probes"]=max((sum(e.bits[k,c] for c in ("kie","data","probe"))/(cap*(windows+1)*DT) for k,(cap,p) in topo.links.items()),default=0)
    if e.memory_pool is not None:
        metrics["memory_model"]=e.memory_pool.metrics()
    if e.route_table is not None:
        metrics["route_model"]=e.route_table.metrics()
    if report_cache is not None:
        metrics["report_cache"]=report_cache.metrics()
        if report_freeze_mode!="full":metrics["report_cache"]["mode"]=report_freeze_mode
    if e.service_policy is not None:
        metrics["service_policy_model"]=e.service_policy.metrics()
        metrics["service_policy_rows"]=e.service_policy.rows
    return df,eps,metrics

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--hours",type=int,default=24)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--benign",action="store_true");p.add_argument("--profile",choices=("legacy","moderate","busy","peak"),default="legacy");p.add_argument("--flow-history",action="store_true");p.add_argument("--replay",action="store_true");p.add_argument("--without-truthful",action="store_true");p.add_argument("--edge-context",action="store_true");p.add_argument("--stage",action="store_true");p.add_argument("--exposure",action="store_true");p.add_argument("--episode-exposure",action="store_true");p.add_argument("--link-observation",action="store_true");p.add_argument("--node-processing",action="store_true");p.add_argument("--processing-telemetry",action="store_true");a=p.parse_args()
    d,e,m=simulate(a.seed,a.hours,not a.benign,a.profile,a.flow_history,a.replay,a.without_truthful,a.edge_context,a.stage,a.exposure,a.episode_exposure,a.link_observation,a.node_processing,a.processing_telemetry);a.output.mkdir(parents=True,exist_ok=True)
    if a.exposure:
        pd.DataFrame(m.pop("exposure_rows"),columns=["nid","t","exposed_messages"]).to_pickle(a.output/"exposure.pkl")
    if a.episode_exposure:
        pd.DataFrame(m.pop("episode_exposure_rows"),columns=["episode","nid","t","messages"]).to_pickle(a.output/"episode_exposure.pkl")
    if a.link_observation:
        links,counts=m.pop("link_reports")
        np.savez_compressed(a.output/"link_reports.npz",links=links,counts=counts)
    d.to_pickle(a.output/"observed.pkl");(a.output/"truth.json").write_text(json.dumps([asdict(x) for x in e]))
    (a.output/"transport.json").write_text(json.dumps(m,indent=2));print(m,flush=True)
if __name__=="__main__":main()
