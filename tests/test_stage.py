import unittest,ast,inspect
from collections import Counter
import numpy as np
from ss7lab.network import Topology,Engine,OPS,stage_count
from ss7lab.monitor import schema,encode,decode,key,stage_features
from ss7lab import stage_development as Q

class StageTest(unittest.TestCase):
    def test_wire_and_count(self):
        t=Topology(7);n=t.ends[0];b=next(x for x in t.ends if x!=n)
        before=len(schema(t,n));t.stage_enabled=True
        self.assertEqual(len(schema(t,n))-before,36)
        c=Counter({("stage","out","sms",0):8})
        self.assertEqual(decode(t,n,1,encode(t,n,1,c,key(7,n)),key(7,n)),Counter(dict(zip(schema(t,n),[c[x] for x in schema(t,n)]))))
        self.assertAlmostEqual(stage_features(c)["stage_reported_out_sms_0"],np.log1p(8))
        e=Engine(t,8);e.stage_observation=True
        e.transaction(n,b,"sms",3);e.run(30)
        self.assertEqual(e.stage_stats[0,n]["stage","out","sms",0],3)
        self.assertEqual(e.stage_stats[0,n]["stage","in","sms",1],3)
        self.assertEqual(e.stage_stats[0,b]["stage","in","sms",0],3)
    def test_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q));c=Counter(n.name for n in tree.body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(list(inspect.signature(Q.run_cal).parameters),["root","prior","prior11","prior14","out"])
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
if __name__=="__main__":unittest.main()
