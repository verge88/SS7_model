import unittest
import numpy as np
import pandas as pd
from ss7lab.episode_development import witnesses,TRAIN,CAL,TEST,diagnostics
from ss7lab import detectors as D

class EpisodeTest(unittest.TestCase):
    def test_witnesses(self):
        d=pd.DataFrame(dict(nid=[1]*10+[2]*8,t=list(range(10))+list(range(8)),
            episode=[-1,2,2,2,2,2,2,-1,-1,-1,-1,3,3,3,3,3,3,-1]))
        y=d.episode.to_numpy()>=0;p=np.arange(len(d),dtype=float)
        q=witnesses(d,p,y,.2)
        self.assertFalse(np.any(q&~y))
        self.assertTrue(q[4:7].all());self.assertTrue(q[14:17].all())
        self.assertFalse(q[1])
        self.assertEqual(len(set(TRAIN+CAL+TEST)),24)
    def test_no_cross_gap(self):
        d=pd.DataFrame(dict(nid=[1]*4,t=[0,1,7,8],episode=[1]*4))
        self.assertFalse(witnesses(d,np.ones(4),np.ones(4,dtype=bool)).any())
if __name__=="__main__":unittest.main()
