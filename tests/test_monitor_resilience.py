import unittest
import numpy as np
import pandas as pd
from ss7lab.monitor_resilience import blackout_plan,policy,history

class ResilienceTests(unittest.TestCase):
    def test_schedule_independent(self):
        d=pd.DataFrame([(90201,n,t) for n in range(6) for t in range(40,720)],columns=["seed","nid","t"])
        mask,plan=blackout_plan(d)
        self.assertEqual(len(plan),4)
        self.assertEqual(int(mask.sum()),2*30*6+2*30*3)
        d["attack"]="anything"
        self.assertTrue(np.array_equal(mask,blackout_plan(d)[0]))
    def test_policy(self):
        a=np.array([2,3,4,0]);b=np.array([1,1,1,2])
        rp={"a":a==2};kp={"a":b==2}
        p,s=policy(a,rp,b,kp,np.array([True,False,False,False]),np.array([False,True,False,True]))
        np.testing.assert_array_equal(s,[2,1,5,2])
        np.testing.assert_array_equal(p["a"],[True,False,False,True])
    def test_past_only_history(self):
        n=45
        d=pd.DataFrame(dict(seed=1,nid=1,t=np.arange(n)))
        for c in ("health_proc_busy_per_message","health_proc_queue_per_message","health_worker_success",
                  "health_mem_pressure","health_mem_reject_ratio","health_route_mismatch","health_route_reject_ratio"):
            d[c]=np.arange(n,dtype=float)
        d.loc[10:20,"health_mem_pressure"]=np.nan
        full=history(d);prefix=history(d.iloc[:30])
        for c in full:pd.testing.assert_series_equal(full[c].iloc[:30],prefix[c])
        self.assertTrue(np.isnan(full["health_mem_delta5"].iloc[20]))
