import ast,inspect,unittest
from ss7lab import feature_development as Q

class FeatureDevelopmentTest(unittest.TestCase):
    def test_protocol_disjoint(self):
        self.assertEqual(Q.TRAIN,tuple(range(51001,51009)))
        self.assertEqual(Q.CAL,tuple(range(55101,55109)))
        self.assertEqual(Q.TEST,tuple(range(55201,55209)))
        self.assertEqual(len(set(Q.TRAIN+Q.CAL+Q.TEST)),24)
        self.assertFalse(set(Q.CAL+Q.TEST)&set(Q.F.CAL+Q.F.TEST))
        self.assertEqual(Q.RAW_CAL,12.)
        self.assertEqual(Q.NOTICE_CAL,1.5)

    def test_candidate_family(self):
        self.assertEqual(Q.ARMS,("hier","temporal","context","full"))
        self.assertEqual(Q.CANDIDATES,("v24",)+Q.ARMS)
        self.assertTrue(all(Q.SPLIT[n]==(Q.BEHAVIOR,) for n in Q.CANDIDATES))

    def test_no_duplicate_entrypoints(self):
        tree=ast.parse(inspect.getsource(Q))
        names=[x.name for x in tree.body if isinstance(x,ast.FunctionDef)]
        self.assertEqual(len(names),len(set(names)))

    def test_forbidden_inference_prefixes(self):
        self.assertIn("local_",Q.FORBIDDEN_PREFIX)
        self.assertIn("tap_",Q.FORBIDDEN_PREFIX)
        self.assertIn("audit",Q.FORBIDDEN_PREFIX)
        self.assertIn("exposure",Q.FORBIDDEN_PREFIX)

if __name__=="__main__":unittest.main()
