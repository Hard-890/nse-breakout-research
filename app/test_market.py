import unittest
from datetime import date
import numpy as np
import pandas as pd
from market import *
from engine import demo, assess

class MarketChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asof=date(2026,12,11); cls.frames,cls.mapping=demo_universe(cls.asof)
        cls.market,cls.sectors=universe_proxy(cls.frames,cls.mapping,cls.asof)
    def test_exact_scores(self):
        a=score(.45,0,0,0,1.1,1,.425,0,0)
        self.assertAlmostEqual(a['S'],5); self.assertAlmostEqual(a['R'],5)
        self.assertAlmostEqual(score(.9,.2,.1,.05,.4,1,.1,.2,.1)['S'],10)
        self.assertAlmostEqual(score(.1,-.2,-.1,-.05,2,1,.8,-.2,-.1)['R'],0)
    def test_missing(self):
        with self.assertRaises(ValueError): score(.45,0,0,0,1,1,np.nan,0,0)
        with self.assertRaises(ValueError): score(.45,0,0,0,1,0,.3,0,0)
    def test_demo(self):
        self.assertEqual(self.market['eligible'],60); self.assertGreaterEqual(self.market['matured'],20)
        self.assertAlmostEqual(self.market['S'],7.776765721457792)
        self.assertEqual(self.sectors.iloc[0].sector,'Demo sector 4')
        self.assertTrue(self.sectors.sector_proxy_score.between(0,100).all())
    def test_coverage(self):
        with self.assertRaises(ValueError): universe_proxy(dict(list(self.frames.items())[:4]),self.mapping,self.asof)
        f=dict(self.frames); f.update({k:v.tail(10) for k,v in list(f.items())[:10]})
        with self.assertRaises(ValueError): universe_proxy(f,self.mapping,self.asof)
    def test_future_exclusion(self):
        f={k:pd.concat([v,v.tail(1).assign(date=pd.Timestamp('2026-12-14'))],ignore_index=True) for k,v in self.frames.items()}
        a,b=universe_proxy(f,self.mapping,self.asof); self.assertEqual(a,self.market); pd.testing.assert_frame_equal(b,self.sectors)
    def test_incomplete_week(self): self.assertEqual(str(latest_week(date(2026,12,15)).date()),'2026-12-11')
    def test_feature_import(self):
        d=pd.DataFrame({'signal_week':pd.date_range(end='2026-12-11',periods=40,freq='W-FRI'),'breadth':.45,'delta':0.,'proxy':100.,'proxy_slope':0.,'vol':1.1,'vol80':1.,'failure':.425,'net_highs':0.})
        a=from_features(d,self.asof); self.assertAlmostEqual(a['S'],5); self.assertAlmostEqual(a['R'],5)
        with self.assertRaises(ValueError): from_features(d.iloc[:-1],self.asof)
        with self.assertRaises(ValueError): from_features(d.assign(proxy_slope=.2),self.asof)
    def test_mapping(self):
        d=pd.DataFrame({'symbol':['X','X'],'sector':['A','B']})
        with self.assertRaises(ValueError): split_universe(d)
    def test_gate_overrides(self):
        rows=[assess(v,self.asof,k) for k,v in demo(self.asof).items()]
        a=apply_context(rows,{'S':8,'R':2},self.sectors,{'DEMO_FRESH':'Demo sector 4'})
        self.assertEqual(a[0]['research_status'],'Market blocked'); self.assertEqual(a[0]['exposure_cap_pct'],0)
        self.assertEqual(next(r for r in a if r['symbol']=='DEMO_EXTENDED')['research_status'],'Extended — wait')
    def test_no_matured(self):
        f={k:v.assign(open=100,high=101,low=99,close=100) for k,v in self.frames.items()}
        a,b=universe_proxy(f,self.mapping,self.asof); self.assertIsNone(a['S']); self.assertEqual(a['matured'],0)

if __name__=='__main__': unittest.main()
