import unittest
from collections import Counter
import numpy as np
from ss7lab.flow_history import FlowHistory,distribution_shift,history_features,HISTORY_FIELDS,MISSING
from ss7lab.network import Topology
from ss7lab.monitor import schema,encode,decode,key

class FlowHistoryTest(unittest.TestCase):
    def test_distribution(self):
        a=Counter({(1,2):20});b=Counter({(1,3):20})
        np.testing.assert_allclose(distribution_shift(a,a),(0,0,0,0))
        np.testing.assert_allclose(distribution_shift(a,b),(1,1,1,0))
        self.assertIsNone(distribution_shift(Counter(),b))
    def test_causal_window_and_reset(self):
        h=FlowHistory();a=Counter({("in","sms",1,2):20})
        b=Counter({("in","sms",1,3):20})
        for i in range(70):x=h.push(i,a)
        self.assertEqual(x["history","in","sms","js"],0)
        for i in range(70,80):x=h.push(i,b)
        self.assertEqual(x["history","in","sms","js"],10000)
        self.assertEqual(x["history","in","sms","novel_mass"],10000)
        self.assertEqual(len(h.rq),10);self.assertEqual(len(h.bq),60)
        x=h.push(90,b);self.assertEqual(x["history","in","sms","js"],MISSING)
    def test_wire_missing(self):
        t=Topology(7);n=t.ends[0];t.context_enabled=True
        old=len(schema(t,n));t.flow_history_enabled=True
        self.assertEqual(len(schema(t,n))-old,48)
        c=FlowHistory().push(0,Counter());k=key(7,n);p=encode(t,n,1,c,k)
        q=decode(t,n,1,p,k);self.assertIsNotNone(q)
        self.assertTrue(np.isnan(history_features(q)["history_in_sms_js"]))
if __name__=="__main__":unittest.main()
