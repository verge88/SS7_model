import unittest,ast,inspect
from collections import Counter
import numpy as np
from ss7lab.network import Topology,OPS
from ss7lab.link_observation import link_snapshot
from ss7lab import topology_development as Q

class TopologyScoreTest(unittest.TestCase):
    def test_snapshot(self):
        t=Topology(7);u=t.ends[0];v=min(t.adj[u]);fresh={u:Counter({("out",v,"sms"):8}),v:Counter({("in",u,"sms"):10})}
        i=OPS.index("sms")
        self.assertEqual(link_snapshot(t,fresh,[(u,v)])[0,i],9)
        self.assertTrue(np.isnan(link_snapshot(t,{u:fresh[u]},[(u,v)])[0,i]))
        e=t.external[0];g=min(t.adj[e])
        self.assertEqual(link_snapshot(t,{g:Counter({("in",e,"sms"):7})},[(e,g)])[0,i],7)
    def test_templates(self):
        t=Topology(7);links=sorted(t.links);nodes,star,path=Q.templates(t,links)
        self.assertEqual(path.shape,(len(OPS),len(links),len(nodes)))
        self.assertTrue((path>=0).all());self.assertEqual(nodes,sorted(t.monitored))
        self.assertTrue(np.any((path>0)&(star==0)))
    def test_projection_and_causality(self):
        w=np.array([[1.,0.],[1.,1.],[0.,1.]])
        z=np.array([[3.,3.,0.],[3.,np.nan,0.]])
        x=Q.projection(z,w)
        self.assertGreater(x[0,0],x[0,1]);self.assertTrue(np.isnan(x[1]).all())
        a=np.arange(200,dtype=float)[:,None]+np.ones((200,3));b=a.copy();b[150:]+=100
        np.testing.assert_allclose(Q.residuals(a,5)[:150],Q.residuals(b,5)[:150],equal_nan=True)
    def test_entrypoints(self):
        c=Counter(n.name for n in ast.parse(inspect.getsource(Q)).body if isinstance(n,ast.FunctionDef))
        self.assertTrue(all(v==1 for v in c.values()))
        self.assertEqual(len(set(Q.CAL+Q.TEST)),16)
if __name__=="__main__":unittest.main()
