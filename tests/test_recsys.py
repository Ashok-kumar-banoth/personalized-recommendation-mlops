import json
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from pathlib import Path
import numpy as np
from recsys.data import fixture,split,validate,audit
from recsys.models import fit,matrices,als,bpr,SPECS
from recsys.evaluate import metrics,evaluate,paired_bootstrap
from recsys.registry import write_model,read_model
from recsys.monitor import monitor,js_divergence
from recsys.serve import Service,server

class TestRec(unittest.TestCase):
    def setUp(self):
        self.events,self.titles=fixture()
        self.train,self.val,self.test=split(self.events)
    def test_split(self):
        self.assertLess(self.train[:,3].max(),self.val[:,3].min())
        self.assertLess(self.val[:,3].max(),self.test[:,3].min())
        self.assertEqual(sum(map(len,(self.train,self.val,self.test))),len(self.events))
    def test_ties(self):
        events=self.events.copy();events[:,3]=(events[:,3]//100)*100
        a,b,c=split(events);self.assertLess(a[:,3].max(),b[:,3].min());self.assertLess(b[:,3].max(),c[:,3].min())
    def test_invalid(self):
        bad=self.events.copy();bad[0,2]=6
        with self.assertRaises(ValueError):validate(bad)
    def test_duplicate(self):
        with self.assertRaises(ValueError):validate(np.vstack([self.events,self.events[:1]]))
    def test_audit(self):
        self.assertEqual(audit(self.events)["events"],600)
    def test_binary(self):
        u,i,seen,p=matrices(self.train)
        self.assertEqual(seen.sum(),len(self.train));self.assertEqual(p.sum(),sum(self.train[:,2]>=4))
    def test_catalog_causal(self):
        m=fit(self.train,"popularity");self.assertEqual(set(m.items),set(self.train[:,1]))
    def test_all_models_mask(self):
        for name in SPECS:
            m=fit(self.train,name)
            for u in m.users[:3]:
                ids,s=m.recommend(u,10)
                self.assertFalse(set(ids)&set(self.train[self.train[:,0]==u,1]))
                self.assertEqual(len(ids),len(set(ids)));self.assertTrue(np.all(np.isfinite(s)))
    def test_cold_fallback(self):
        pop=fit(self.train,"popularity")
        for name in SPECS:
            np.testing.assert_array_equal(fit(self.train,name).recommend(999)[0],pop.recommend(999)[0])
    def test_no_positive_fallback(self):
        data=np.array([[1,1,1,1],[2,2,5,2],[2,3,5,3]])
        m=fit(data,"als-16");self.assertEqual(m.recommend(1,1)[0][0],2)
    def test_tie_order(self):
        m=fit(np.array([[1,2,5,1],[2,1,5,2]]),"popularity")
        self.assertEqual(m.recommend(3,2)[0].tolist(),[1,2])
    def test_bounds(self):
        m=fit(self.train,"popularity")
        for k in (0,101):
            with self.assertRaises(ValueError):m.recommend(1,k)
    def test_metrics(self):
        m=metrics([2,1,3],{1,4},3)
        np.testing.assert_allclose(m,[.5,1/3,(1/np.log2(3))/(1+1/np.log2(3)),1])
    def test_unavailable(self):
        m=fit(self.train,"popularity")
        r=evaluate(m,np.array([[999,9999,5,9999]]));self.assertEqual(r["unavailable_targets"],1);self.assertEqual(r["overall"]["recall"],0)
    def test_als_repeat(self):
        _,_,_,p=matrices(self.train)
        a,b=als(p,rank=4,epochs=2);c,d=als(p,rank=4,epochs=2)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    def test_bpr_repeat(self):
        _,_,seen,p=matrices(self.train)
        a,b=bpr(p,seen,rank=4,epochs=2);c,d=bpr(p,seen,rank=4,epochs=2)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    def test_bpr_dense(self):
        p=np.ones((2,2));a,b=bpr(p,p.astype(bool),epochs=1,rank=2)
        self.assertTrue(np.isfinite(a).all())
    def test_bootstrap_identity(self):
        m=fit(self.train,"popularity");r=paired_bootstrap(m,m,self.val)
        self.assertEqual(r["user_bootstrap_95_ci"],[0.,0.])
    def test_registry_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            m=fit(self.train,"als-16");v=write_model(m,d,{"name":m.name})
            np.testing.assert_array_equal(read_model(d,v).recommend(1)[0],m.recommend(1)[0])
            self.assertEqual(write_model(m,d,{"name":m.name}),v)
    def test_registry_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            v=write_model(fit(self.train,"popularity"),d,{"name":"popularity"})
            (Path(d)/v/"model.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):read_model(d,v)
    def test_registry_traversal(self):
        with self.assertRaises(ValueError):read_model(".","../")
    def test_js(self):
        self.assertAlmostEqual(js_divergence([1,0],[1,0]),0)
        self.assertAlmostEqual(js_divergence([1,0],[0,1]),1,places=8)
    def test_drift(self):
        m=fit(self.train,"popularity");r=monitor(self.train,np.array([[999,999,1,9999]]),m.users,m.items)
        self.assertTrue(r["alerts"]["unknown_users"]);self.assertTrue(r["alerts"]["unknown_items"])
    def test_http(self):
        service=Service(fit(self.train,"als-16"),self.titles,"test")
        with server(service,0) as srv:
            thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
            try:
                url=f"http://127.0.0.1:{srv.server_port}"
                def get(p):return json.loads(urllib.request.urlopen(url+p).read())
                self.assertEqual(get("/health")["status"],"ready")
                self.assertEqual(get("/recommend?user=999&k=3")["route"],"popularity")
                self.assertEqual(len(get("/recommend?user=1&k=3")["items"]),3)
                with self.assertRaises(urllib.error.HTTPError):get("/recommend?user=1&k=0")
                self.assertEqual(get("/metrics")["requests"],2);self.assertEqual(get("/metrics")["errors"],1)
                self.assertIn(b"Movie recommendation lab",urllib.request.urlopen(url+"/").read())
            finally:srv.shutdown();thread.join()

if __name__=="__main__":unittest.main()
