import ast,inspect,unittest
from ss7lab import irsf_development as Q

class IRSFDevelopmentTest(unittest.TestCase):
    def test_protocol_disjoint(self):
        self.assertEqual(Q.TRAIN,tuple(range(58001,58009)))
        self.assertEqual(Q.CAL,tuple(range(59101,59109)))
        self.assertEqual(Q.TEST,tuple(range(59201,59209)))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
        self.assertFalse(set(Q.CAL+Q.TEST)&set(Q.P.CAL+Q.P.TEST))

    def test_candidate_family(self):
        self.assertEqual(Q.ARMS,("service","context","temporal"))
        self.assertEqual(Q.CANDIDATES,("proc",)+Q.ARMS)
        self.assertEqual(Q.SPLIT,(Q.BEHAVIOR,))

    def test_quality_prioritizes_weak_class_to_90(self):
        a=dict(worst=.89,recall=.99,macro=.95,truthful=1.,
               worst_raw=1.,worst_notice=0.,total_raw=1.)
        b=dict(worst=.90,recall=.95,macro=.94,truthful=1.,
               worst_raw=2.,worst_notice=0.,total_raw=2.)
        self.assertGreater(Q.quality(b),Q.quality(a))

    def test_no_duplicate_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q))
        names=[x.name for x in tree.body if isinstance(x,ast.FunctionDef)]
        self.assertEqual(len(names),len(set(names)))

if __name__=="__main__":unittest.main()
