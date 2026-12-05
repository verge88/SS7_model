import unittest
import numpy as np
import pandas as pd
from ss7lab.network import Topology,Engine,OPS
from ss7lab.simulator import Episode,schedule
from ss7lab.service_policy import ServicePolicy,extend_policy_schedule
from ss7lab.service_policy_evidence import policy_decision,TEST
from ss7lab.fault_scenarios import fault_schedule
from ss7lab.worker_faults import extend_schedule
from ss7lab.memory_faults import extend_memory_schedule
from ss7lab.route_faults import extend_route_schedule

class ServicePolicyTests(unittest.TestCase):
    def test_admit_and_audit(self):
        t=Topology(1);e=Engine(t,1);p=ServicePolicy(e,1);n=t.monitored[0]
        p.begin(0,[Episode(1,"maintenance",n,0,1,1.)],[])
        op=next(iter(set(OPS)-p.expected[n]))
        self.assertFalse(p.admit(n,op,5))
        self.assertEqual(p.observe(n,OPS)["mismatch"],0)
        p.begin(1,[],[Episode(2,"service_config_fault",n,1,2,2.)])
        blocked=set(OPS)-p.installed[n];self.assertEqual(len(blocked),2)
        op=next(iter(blocked));self.assertFalse(p.admit(n,op,7))
        self.assertEqual(p.observe(n,[op])["mismatch"],1)
        self.assertTrue(p.admit(n,next(iter(p.installed[n])),3))
        self.assertEqual(p.observe(n,[])["observed"],0)
        p.begin(2,[],[]);self.assertTrue(p.admit(n,op,7))
        self.assertEqual(p.metrics()["authorized_rejected"],5)
        self.assertEqual(p.metrics()["unexpected_rejected"],7)
    def test_missing_and_label_independence(self):
        a=pd.DataFrame(dict(observed=[0,3,2],mismatch=[0,0,1],authorized_disabled=[0,1,0]))
        self.assertEqual(policy_decision(a).tolist(),[0,1,2])
        a["fault"]="service_config_fault"
        self.assertEqual(policy_decision(a).tolist(),[0,1,2])
    def test_schedule(self):
        for seed in TEST:
            t=Topology(seed);e=schedule(t,np.random.default_rng(seed+200000),720,placement_fallback=[])
            f=extend_schedule(t,e,fault_schedule(t,e,720,seed,Episode),720,seed,Episode)
            f=extend_memory_schedule(t,e,f,720,seed,Episode)
            f=extend_route_schedule(t,e,f,720,seed,Episode)
            g=extend_policy_schedule(t,e,f,720,seed,Episode)
            self.assertEqual(g[:len(f)],f);self.assertEqual(len(g)-len(f),8)
            for x in g[len(f):]:
                self.assertTrue(all(x.node!=y.node or x.stop+2<=y.start or x.start>=y.stop+2 for y in e+f))
            for role in ("SP","STP","SCP","IGW"):
                self.assertEqual(sum(t.nodes[x.node].role==role for x in g[len(f):]),2)
