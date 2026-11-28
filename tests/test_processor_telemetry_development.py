import ast,inspect,unittest
from ss7lab import processor_telemetry_development as Q
from ss7lab.monitor import schema,processor_features
from ss7lab.network import Topology,Engine
from collections import Counter

class ProcessorTelemetryDevelopmentTest(unittest.TestCase):
    def test_protocol_disjoint(self):
        self.assertEqual(Q.TRAIN,tuple(range(58001,58009)))
        self.assertEqual(Q.CAL,tuple(range(58101,58109)))
        self.assertEqual(Q.TEST,tuple(range(58201,58209)))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
        self.assertFalse(set(Q.TRAIN+Q.CAL+Q.TEST)&set(Q.P.TRAIN+Q.P.CAL+Q.P.TEST))

    def test_kie_schema_extension_is_optional(self):
        t=Topology(9);n=t.monitored[0]
        self.assertNotIn(("proc","busy_us"),schema(t,n))
        t.processing_telemetry_enabled=True
        s=schema(t,n)
        self.assertIn(("proc","messages"),s)
        self.assertIn(("proc","busy_us"),s)
        self.assertIn(("proc","queue_us"),s)

    def test_processor_features_are_generic(self):
        c=Counter({("proc","messages"):100,("proc","busy_us"):12000,("proc","queue_us"):5000})
        f=processor_features(c)
        self.assertGreater(f["proc_messages"],0)
        self.assertGreater(f["proc_busy_ms"],0)
        self.assertGreater(f["proc_queue_ms"],0)

    def test_engine_records_baseline_processing_telemetry(self):
        t=Topology(10);t.processing_telemetry_enabled=True
        a=next(n for n in t.monitored if t.adj[n]);b=next(iter(t.adj[a]))
        e=Engine(t,125)
        e.send(a,b,"sms",10,100,lambda ok:None,kind="data")
        epoch=int(e.now//30)
        c=e.stats[epoch,a]
        self.assertGreater(c["proc","messages"],0)
        self.assertGreater(c["proc","busy_us"],0)

    def test_no_duplicate_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q))
        names=[x.name for x in tree.body if isinstance(x,ast.FunctionDef)]
        self.assertEqual(len(names),len(set(names)))

if __name__=="__main__":unittest.main()
