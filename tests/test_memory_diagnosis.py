import unittest
from types import SimpleNamespace
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.simulator import schedule,Episode
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule as workers
from ss7lab.memory_faults import extend_schedule,MemoryPlant
from ss7lab.memory_diagnosis import TRAIN,CAL,TEST,CAUSES

class MemoryTests(unittest.TestCase):
    def test_schedule(self):
        for seed in TRAIN+CAL+TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=workers(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            z=extend_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(z,extend_schedule(t,e,f,720,seed,Episode))
            self.assertEqual(z[:len(f)],f)
            new=z[len(f):]
            self.assertEqual(len(new),12)
            self.assertEqual(sum(x.mode=="overlap" for x in new),4)
            self.assertEqual(sum(x.mode=="standalone" for x in new),8)
            for x in new:
                self.assertEqual(x.kind,"memory_retention")
                self.assertFalse(any(y.node==x.node and y.start<x.stop and x.start<y.stop for y in f))
            for n in t.monitored:
                spans=sorted((x.start,x.stop) for x in z if x.node==n)
                self.assertTrue(all(b<=c for (_,b),(c,_) in zip(spans,spans[1:])))
    def test_plant(self):
        t=Topology(7);n=t.ends[0];a=MemoryPlant(t,7);b=MemoryPlant(t,7)
        fault=SimpleNamespace(node=n,kind="memory_retention",severity=.075)
        for w in range(12):
            a.begin(w,[fault]);b.begin(w,[])
            da=a.service(n,int(a.ref[n]));db=b.service(n,int(b.ref[n]))
            self.assertGreaterEqual(da,db)
            a.close(w);b.close(w)
        self.assertGreater(a.retained[n],.6)
        self.assertGreater(a.fraction(n),b.fraction(n))
        old=a.samples[11,n].copy()
        retained=a.retained[n];a.begin(12,[])
        self.assertLess(a.retained[n],retained)
        obs=a.observe(11,n)
        self.assertEqual(obs["health_memory_valid"],old["health_memory_valid"])
        if old["health_memory_valid"]:self.assertEqual(obs["health_memory_fraction"],old["health_memory_fraction"])
        else:self.assertTrue(np.isnan(obs["health_memory_fraction"]))
        self.assertEqual(set(obs),{"health_memory_valid","health_memory_fraction"})
    def test_engine_cost(self):
        t=Topology(7);n=t.ends[0];m=t.ends[1]
        a=Engine(t,8);a.topo.processing_telemetry_enabled=True
        plant=MemoryPlant(t,7);a.memory_plant=plant
        plant.begin(0,[SimpleNamespace(node=n,kind="memory_retention",severity=.075)])
        plant.retained[n]=.8
        a.send(n,m,"sms",2,100,lambda ok:None)
        self.assertGreater(a.stats[0,n]["proc","busy_us"],240)
