import unittest
import importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class ArchitectureTests(unittest.TestCase):
    def test_feature_exclusion(self):
        from ss7lab import architecture_ablation as A
        c=["reported_log_in","reported_proc_busy_ms","norm_reported_in_voice_5_share","norm_reported_in_voice_peerdelta","role_SP","peer_voice","zone_in","kie_rtt","tap_voice","episode","local_log_in"]
        self.assertEqual(A.local_columns(c),c[:3]+["role_SP"])
        self.assertNotIn("reported_proc_busy_ms",A.C.no_proc(A.local_columns(c)))
    def test_local_monitor_no_exchange(self):
        from ss7lab import architecture_ablation as A
        from ss7lab.network import Topology,Engine
        from collections import Counter
        e=Engine(Topology(65001),165001)
        h=A.LocalMonitor(e,65001);claims={n:Counter() for n in e.topo.monitored}
        h.poll(0,claims)
        self.assertEqual(h.local,claims);self.assertEqual(h.issued,0)
        self.assertEqual(h.received,0);self.assertEqual(h.management_bytes,0)
        self.assertFalse(e.events);self.assertFalse(h.fresh)
    def test_flat_single_collector(self):
        from ss7lab import architecture_ablation as A
        from ss7lab.network import Topology,Engine
        from collections import Counter
        e=Engine(Topology(65002),165002);h=A.FlatMonitor(e,65002)
        h.poll(0,{n:Counter() for n in e.topo.monitored})
        self.assertEqual(h.issued,len(e.topo.monitored))
        self.assertEqual({event[3][1] for event in e.events},{e.topo.masters[1]})
    def test_seed_pairing(self):
        from ss7lab import architecture_ablation as A
        self.assertEqual(len(A.PHASES),17)
        self.assertEqual(len({A.E.seed_for(r,p) for r in A.E.RUNS for p in A.PHASES}),170)
        self.assertEqual(len(A.NAMES),7)
if __name__=="__main__":unittest.main()
