import itertools
import unittest
import numpy as np
import pandas as pd
from scipy.special import xlogy
from quant_research import derivatives as d, fx, energy, credit

class Derivatives(unittest.TestCase):
    a=(100,100,1,.05,.2)
    def test_reference(self):
        self.assertAlmostEqual(d.black_scholes(*self.a),10.450583572185565,places=10)
    def test_parity(self):
        self.assertAlmostEqual(d.black_scholes(*self.a)-d.black_scholes(*self.a,kind="put"),100-100*np.exp(-.05))
    def test_limits(self):
        self.assertEqual(d.black_scholes(100,100,0,.05,.2),0)
        self.assertAlmostEqual(d.black_scholes(100,100,1,.05,0),100-100*np.exp(-.05))
    def test_greeks(self):
        h=.001; S,K,T,r,v=self.a
        g=d.greeks(*self.a)
        self.assertAlmostEqual(g["delta"],(d.black_scholes(S+h,K,T,r,v)-d.black_scholes(S-h,K,T,r,v))/(2*h),places=7)
        self.assertAlmostEqual(g["vega"],(d.black_scholes(S,K,T,r,v+h)-d.black_scholes(S,K,T,r,v-h))/(2*h),places=4)
    def test_numerical(self):
        bs=d.black_scholes(*self.a)
        self.assertLess(abs(d.binomial(*self.a,steps=1000)-bs),.01)
        mc=d.monte_carlo(*self.a,n=200000)
        self.assertLess(abs(mc["price"]-bs),4*mc["se"])
        self.assertAlmostEqual(d.implied_vol(bs,*self.a[:4]),.2,places=10)
    def test_invalid(self):
        with self.assertRaises(ValueError): d.black_scholes(0,100,1,.05,.2)
        with self.assertRaises(ValueError): d.implied_vol(101,*self.a[:4])
    def test_hedge(self):
        a=d.hedge_experiment(*self.a,12); b=d.hedge_experiment(*self.a,252)
        self.assertLess(np.mean(b*b),np.mean(a*a))

class FX(unittest.TestCase):
    def test_release_and_label(self):
        q,m=fx.demo_data(); p=fx.prepare(q,m)
        self.assertTrue((p.available_at<p.date).all())
        self.assertTrue((p.entry_date>p.date).all()); self.assertTrue((p.exit_date>p.entry_date).all())
        self.assertLess(p.date.max(),q.date.iloc[-2])
    def test_prefix_invariance(self):
        q,m=fx.demo_data(); q=q.iloc[:250]; p=fx.prepare(q,m)
        q2=q.copy(); q2.loc[q2.index[-1],"price"]*=2
        p2=fx.prepare(q2,m)
        pd.testing.assert_frame_equal(p.iloc[:-1],p2.iloc[:-1])
        a=fx.walk_forward(p,min_train=80); b=fx.walk_forward(p2,min_train=80)
        pd.testing.assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
        self.assertTrue((a.training_cutoff<a.date).all())
    def test_cost(self):
        p=fx.prepare(*fx.demo_data()); a=fx.walk_forward(p,min_train=100,cost_bps=0); b=fx.walk_forward(p,min_train=100,cost_bps=4)
        self.assertTrue((b.net_return<=a.net_return+1e-12).all())

class Energy(unittest.TestCase):
    def test_storage(self):
        table,val=energy.optimize_storage([10,12],100,100,100,holding_cost=.1)
        self.assertAlmostEqual(val,190)
        np.testing.assert_allclose(table.inventory,[100,0])
    def test_inventory(self):
        s,v=energy.optimize_storage([5,10,2,8],5,3,2,transaction_cost=.1)
        self.assertTrue((s.inventory>=-1e-8).all()); self.assertTrue((s.inventory<=5+1e-8).all())
        self.assertAlmostEqual(s.inventory.iloc[-1],0)
        np.testing.assert_allclose(s.inventory,(s.injection-s.withdrawal).cumsum(),atol=1e-8)
        self.assertAlmostEqual(s.discounted_cashflow.sum(),v)
    def test_reject_invalid(self):
        with self.assertRaises(ValueError): energy.optimize_storage([10,12],100,-5,100)
    def test_forecast_no_future(self):
        p=pd.Series(np.linspace(10,15,36),index=pd.date_range("2020-01-31",periods=36,freq="ME"))
        r=energy.forecast(p); p.iloc[-1]*=2; s=energy.forecast(p)
        pd.testing.assert_frame_equal(r.drop(columns="actual"),s.drop(columns="actual"))

class Credit(unittest.TestCase):
    def test_exhaustive(self):
        x=np.arange(6); y=np.array([1,1,0,1,0,0])
        table,ll=credit.segment(x,y,3)
        def score(cuts):
            total=0
            for a,b in zip([0,*cuts],[*cuts,len(y)]):
                n=b-a;k=y[a:b].sum();p=k/n
                total+=xlogy(k,p)+xlogy(n-k,1-p)
            return total
        self.assertAlmostEqual(ll,max(score(c) for c in itertools.combinations(range(1,len(y)),2)))
        self.assertTrue(np.all(np.diff(table.pd)<=0))
    def test_gaps(self):
        t,ll=credit.segment([500,600,700,800],[1,1,0,0],2)
        self.assertEqual(ll,0)
        p=credit.predict([300,550,650,750,900],t)
        self.assertTrue(np.isfinite(p).all()); self.assertTrue(np.all(np.diff(p)<=0))
    def test_min_count(self):
        with self.assertRaises(ValueError): credit.segment([1,2],[0,1],2,min_count=2)

if __name__=="__main__": unittest.main()
