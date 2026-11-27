import unittest
from collections import Counter
import numpy as np
import pandas as pd
from ss7lab.network import Topology,Engine
from ss7lab.monitor import Hierarchy,encode,decode,key,schema,peer_evidence,measured
from ss7lab.detectors import confirmation,cut,alarms,columns,TRAIN,CAL,TEST,calibrate,feasible,budget_counts,measure
from ss7lab.simulator import schedule,CLASSES,claimed_report
class TestModel(unittest.TestCase):
    def test_routes(self):
        t=Topology(9)
        for a in t.ends+t.external:
            for b in t.ends+t.external:
                p=t.path(a,b);self.assertEqual(p[0],a);self.assertEqual(p[-1],b)
                self.assertEqual(len(set(p)),len(p))
                self.assertTrue(all(t.nodes[n].role in ("STP","IGW") for n in p[1:-1]))
        self.assertTrue(all(n!=m for n,m in t.owner.items()))
    def test_transport(self):
        t=Topology(8);e=Engine(t,9);a,b=t.ends[:2];results=[]
        e.send(a,b,"sms",2,100,results.append);e.run(10)
        self.assertEqual(results,[True])
        self.assertEqual(sum(v for k,v in e.stats[0,a].items() if k[0]=="out"),2)
        for u,v in t.links:self.assertEqual(e.stats[0,u]["out",v,"sms"],e.stats[0,v]["in",u,"sms"])
        e.failed=frozenset(t.links);e.send(a,b,"sms",1,100,results.append);self.assertEqual(results[-1],False)
    def test_kie(self):
        t=Topology(7);n=t.monitored[0];c=Counter({schema(t,n)[0]:12});k=key(7,n);p=encode(t,n,1,c,k)
        self.assertEqual(decode(t,n,1,p,k)[schema(t,n)[0]],12)
        self.assertIsNone(decode(t,n,2,p,k));self.assertIsNone(decode(t,n,1,p[:-1]+bytes([p[-1]^1]),k))
        e=Engine(t,7);h=Hierarchy(e,7);e.run(30);h.poll(0,{n:Counter() for n in t.monitored});e.run(60)
        self.assertGreater(h.received,0);self.assertEqual(h.received,len(h.fresh))
    def test_calibration(self):
        d=pd.DataFrame({"nid":[1,1,1,2,2,2],"t":[0,1,2,0,1,3]})
        z=confirmation(d,np.ones(6));self.assertEqual(z[2],1);self.assertEqual(z[-1],-np.inf)
        self.assertEqual(alarms(d,{"a":np.array([1.,0.,1.,0.,0.,0.]),"b":np.array([0.,1.,0.,0.,0.,0.])}),[])
        self.assertEqual(cut([.2,.3,.3],0,1),.3)
        self.assertEqual(len(set(TRAIN+CAL+TEST)),len(TRAIN+CAL+TEST))
        self.assertEqual(columns(pd.DataFrame(columns=["local_x","attack","mode","severity","episode","tap_x"]),"local"),["local_x"])
    def test_peer_evidence(self):
        t=Topology(7);n=t.ends[0];ps=sorted(t.adj[n])
        fresh={n:Counter()}
        for p in ps:
            fresh[p]=Counter({("in",n,"sms"):100})
            fresh[n]["out",p,"sms"]=70
        v=peer_evidence(n,t,fresh,"sms")
        self.assertGreater(v[1],0);self.assertEqual(v[3],1.)
        self.assertEqual(v[6],len(ps))
        self.assertTrue(np.isnan(peer_evidence(n,t,{},"sms")[0]))
        self.assertEqual(measured(Counter(),np.random.default_rng(1)),Counter())
    def test_joint_budget(self):
        # Ties, mixed transitions, multiple heads and float32 scores.
        n=2880
        d=pd.DataFrame({"nid":np.ones(n,int),"t":np.arange(n),"episode":np.full(n,-1),"attack":"normal","role":"SP","mode":"","severity":0.,"seed":1})
        d.loc[100:130,"episode"]=1;d.loc[100:130,"attack"]="compromise"
        a=np.full(n,.05,np.float32);b=a.copy()
        a[99:132]=.99;a[500:504]=.95;b[600:605]=.96
        a[700:705]=.95;b[800:805]=.96
        p={"compromise":a,"irsf":b}
        c=calibrate([d],[p]);self.assertTrue(feasible([d],[p],c))
        m,_,_=measure(d,p,c,"test",1);self.assertEqual(m["budget_ok"],1)
        raw,false=budget_counts(d,p,c)
        self.assertAlmostEqual(m["raw_day"],len(raw))
        self.assertAlmostEqual(m["notice_day"],len(false))
        z=confirmation(d,np.r_[np.ones(2),-np.inf,np.ones(n-3)])
        self.assertEqual(z[2],-np.inf);self.assertEqual(z[4],-np.inf)
    def test_schedule(self):
        t=Topology(7);e=schedule(t,np.random.default_rng(7),2880)
        self.assertEqual(set(x.kind for x in e if x.kind in CLASSES),set(CLASSES))
        self.assertEqual(sum(x.kind=="compromise" for x in e),24)
        c=Counter({("a",):5});self.assertEqual(claimed_report(c,None,np.random.default_rng(2)),c)
if __name__=="__main__":unittest.main()
