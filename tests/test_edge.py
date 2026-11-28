import unittest
import ast
import inspect
from collections import Counter as DefinitionCounter
from ss7lab import edge_development as edge
from collections import Counter
import math
import numpy as np
import pandas as pd
from ss7lab.network import Topology,OPS
from ss7lab.monitor import edge_context,schema
from ss7lab.edge_development import augment,TRAIN,CAL,TEST

class EdgeTest(unittest.TestCase):
    def test_no_shadowed_entrypoints(self):
        tree=ast.parse(inspect.getsource(edge))
        definitions=DefinitionCounter(n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)))
        self.assertTrue(all(v==1 for v in definitions.values()),definitions)
        self.assertEqual(list(inspect.signature(edge.run_cal).parameters),["root","prior","prior11","prior14","out"])
        self.assertEqual(list(inspect.signature(edge.evaluate).parameters),["root","prior","prior11","prior14","out"])
    def test_existing_payload_and_peer(self):
        t=Topology(7);n=t.ends[0];a,b=sorted(t.adj[n])
        c={n:Counter({("in",a,"sms"):8,("in",b,"sms"):2}),
           a:Counter({("out",n,"sms"):6}),b:Counter({("out",n,"sms"):4})}
        before=schema(t,n);t.edge_context_enabled=True
        self.assertEqual(before,schema(t,n))
        o=edge_context(t,n,c);p=edge_context(t,n,c,True)
        self.assertAlmostEqual(o["edge_own_in_sms_max"],.8)
        self.assertAlmostEqual(p["edge_peer_in_sms_max"],.6)
        c[n][("in",a,"sms")]=80
        self.assertEqual(p["edge_peer_in_sms_max"],edge_context(t,n,c,True)["edge_peer_in_sms_max"])
        del c[b]
        p=edge_context(t,n,c,True);self.assertAlmostEqual(p["edge_peer_in_sms_coverage"],.5)
        self.assertAlmostEqual(p["edge_peer_in_sms_volume"],math.log1p(6))
        self.assertTrue(np.isnan(edge_context(t,n,{},True)["edge_peer_in_sms_volume"]))
    def test_causal(self):
        d=pd.DataFrame(dict(nid=1,t=np.arange(200),edge_own_in_sms_volume=np.arange(200,dtype=float)))
        a=augment(d);q=d.copy();q.loc[q.t>150,"edge_own_in_sms_volume"]=10000
        b=augment(q);pd.testing.assert_frame_equal(a.loc[d.t<=150],b.loc[d.t<=150])
        self.assertEqual(len(set(TRAIN+CAL+TEST)),24)
if __name__=="__main__":unittest.main()
