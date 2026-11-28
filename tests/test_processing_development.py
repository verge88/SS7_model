import ast,inspect,unittest
from ss7lab import processing_development as Q
from ss7lab.network import Topology,Engine

class ProcessingDevelopmentTest(unittest.TestCase):
    def test_protocol_disjoint(self):
        self.assertEqual(Q.TRAIN,tuple(range(57001,57009)))
        self.assertEqual(Q.CAL,tuple(range(57101,57109)))
        self.assertEqual(Q.TEST,tuple(range(57201,57209)))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
        self.assertFalse(set(Q.TRAIN+Q.CAL+Q.TEST)&set(Q.F.TRAIN+Q.F.CAL+Q.F.TEST))
        self.assertEqual(Q.RAW_CAL,12.)
        self.assertEqual(Q.NOTICE_CAL,1.5)

    def test_candidate_family(self):
        self.assertEqual(Q.ARMS,("base","temporal"))
        self.assertIn("v24",Q.CANDIDATES)
        self.assertIn("stp_temporal",Q.CANDIDATES)
        self.assertIn("all_temporal",Q.CANDIDATES)
        self.assertTrue(all(Q.SPLIT[n]==(Q.BEHAVIOR,) for n in Q.CANDIDATES))

    def test_processor_stress_is_data_only(self):
        t=Topology(7)
        a=next(n for n in t.monitored if t.adj[n])
        b=next(iter(t.adj[a]))
        e=Engine(t,123);e.processor_stress[a]=1.0
        e.send(a,b,"sms",10,100,lambda ok:None,kind="data")
        self.assertGreater(e.processor_free[a],0.)
        x=e.processor_free[a]
        e.send(a,b,"kie",1,50,lambda ok:None,kind="kie")
        self.assertEqual(e.processor_free[a],x)

    def test_no_stress_no_processor_delay(self):
        t=Topology(8)
        a=next(n for n in t.monitored if t.adj[n])
        b=next(iter(t.adj[a]))
        e=Engine(t,124)
        e.send(a,b,"sms",10,100,lambda ok:None,kind="data")
        self.assertEqual(e.processor_free[a],0.)

    def test_no_duplicate_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q))
        names=[x.name for x in tree.body if isinstance(x,ast.FunctionDef)]
        self.assertEqual(len(names),len(set(names)))

if __name__=="__main__":unittest.main()
