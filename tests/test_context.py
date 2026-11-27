import unittest
from collections import Counter
import numpy as np
from ss7lab.network import Topology,Engine
from ss7lab.monitor import schema,summarize_flows,context_features,encode,decode,key
from ss7lab.context_development import TRAIN,CAL,TEST

class ContextTest(unittest.TestCase):
    def test_wire_and_summary(self):
        t=Topology(7);n=t.ends[0];old=len(schema(t,n));t.context_enabled=True
        self.assertEqual(len(schema(t,n))-old,72)
        a,b=t.ends[:2];c=summarize_flows(t,Counter({("in","sms",a,b):10,("in","sms",b,a):10}))
        self.assertEqual(c["context","in","sms","pairs"],2)
        self.assertEqual(c["context","in","sms","entropy"],10000)
        self.assertEqual(c["context","in","sms","top_share"],5000)
        k=key(7,n);p=encode(t,n,5,c,k);q=decode(t,n,5,p,k)
        self.assertEqual(q["context","in","sms","pairs"],2)
        self.assertAlmostEqual(context_features(q)["context_in_sms_top_share"],.5)
    def test_only_delivered_flows(self):
        t=Topology(8);e=Engine(t,9);e.flow_observation=True;a,b=t.ends[:2]
        e.send(a,b,"sms",2,100,lambda ok:None);e.run(5)
        self.assertEqual(e.flow[0,a]["out","sms",a,b],2)
        self.assertEqual(e.flow[0,b]["in","sms",a,b],2)
        e.failed=frozenset(t.links);e.send(a,b,"sms",4,100,lambda ok:None)
        self.assertEqual(e.flow[0,a]["out","sms",a,b],2)
    def test_split(self):
        self.assertEqual(len(set(TRAIN+CAL+TEST)),12)
if __name__=="__main__":unittest.main()
