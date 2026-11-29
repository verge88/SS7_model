import unittest
import importlib.util
@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"torch optional outside benchmark")
class RobustTests(unittest.TestCase):
    def test_seed_protocol(self):
        from ss7lab import robust_processor as R
        seen=[]
        for r in R.E.RUNS:
            a=[R.seed_for(r,p) for p in R.TRAIN+R.CAL]
            b={R.seed_for(r,p) for p in R.TEST}
            self.assertEqual(len(b),1)
            self.assertEqual(len(set(a)|b),17)
            seen.extend(a+list(b))
            for phases in (R.TRAIN,R.CAL):
                conditions=[R.parameters(r,p)[0] for p in phases]
                self.assertEqual(set(conditions),set(R.CONDITIONS[:4]))
                self.assertTrue(all(conditions.count(c)==2 for c in set(conditions)))
            self.assertEqual(len({R.profile_for(r,p) for p in R.TEST}),1)
            self.assertEqual(R.parameters(r,"test_weak_background"),("weak_background",.25,True))
        self.assertEqual(len(set(seen)),170)
        self.assertTrue(all(s>72010 for s in seen))
    def test_feature_restrictions(self):
        from ss7lab import robust_processor as R
        cols=["reported_log_in","reported_proc_busy_ms","norm_reported_in_voice_5_share","peer_voice","zone_in","kie_rtt","role_SP","processor_foo"]
        a,b=R.indices(cols,"evidence")
        self.assertNotIn(1,a);self.assertNotIn(7,a)
        self.assertTrue(set(b)<=set(a))
        self.assertIn(3,b)
    def test_all_arms(self):
        from ss7lab import robust_processor as R
        self.assertEqual(len(R.ALL),6)
        self.assertEqual(len(R.HYBRIDS),3)
if __name__=="__main__":unittest.main()
