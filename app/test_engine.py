from datetime import date
from unittest.mock import Mock
import unittest
import pandas as pd
from engine import *
from provider import Upstox

class Checks(unittest.TestCase):
    def setUp(self): self.asof=date(2026,12,11); self.d=demo(self.asof)
    def test_demo(self):
        a={k:assess(v,self.asof,k) for k,v in self.d.items()}
        self.assertTrue(a['DEMO_FRESH']['status'].endswith('— research'))
        self.assertEqual(a['DEMO_NEAR']['status'],'Near pivot — watch')
        self.assertEqual(a['DEMO_EXTENDED']['status'],'Extended — wait')
        self.assertEqual(a['DEMO_WEAK']['status'],'No qualifying setup')
        self.assertEqual(rank(list(a.values()))[0]['symbol'],'DEMO_FRESH')
    def test_gates(self):
        self.assertEqual(gate(None,5)[1],0)
        self.assertEqual(gate(8,None)[1],0)
        self.assertEqual(gate(9,2.49)[1],0)
        for x,y in [(4.99,0),(5,25),(6,50),(7,75),(8,100),(10,100)]: self.assertEqual(gate(x,5)[1],y)
    def test_partial_week(self):
        a=assess(self.d['DEMO_FRESH'],date(2026,12,9),'X')
        self.assertEqual(a['signal_week'],'2026-12-04'); self.assertEqual(a['last_date'],'2026-12-09')
    def test_future_rows(self):
        a=assess(self.d['DEMO_FRESH'],date(2026,12,4),'X')
        b=assess(self.d['DEMO_FRESH'].iloc[:-5],date(2026,12,4),'X')
        self.assertEqual(a,b)
    def test_bad_data(self):
        d=self.d['DEMO_FRESH']; bad=d.copy(); bad.loc[5,'low']=10000
        for f in [bad,pd.concat([d,d.iloc[:1]]),d.tail(30),d.iloc[:-10]]:
            with self.assertRaises(ValueError): assess(f,self.asof,'X')
    def test_symbols(self): self.assertEqual(symbols('NSE:TCS, tcs\nINFY.NS'),['TCS','INFY'])
    def test_pivot(self):
        d=clean(self.d['DEMO_FRESH'],self.asof); w=d.resample('W-FRI').high.max()
        self.assertAlmostEqual(assess(self.d['DEMO_FRESH'],self.asof,'X')['pivot_52w'],w.iloc[-53:-1].max())
    def test_provider_mock(self):
        p=Upstox('not-a-real-token'); p.get=Mock(side_effect=[{'data':[{'segment':'NSE_EQ','instrument_type':'EQ','trading_symbol':'TCS','instrument_key':'NSE_EQ|INE000A01000'}]}, {'data':{'candles':[['2026-12-11T00:00:00+05:30',10,11,9,10,100,0]]}}])
        d=p.history('TCS',self.asof); self.assertEqual(d.close.iloc[0],10); self.assertIn('NSE_EQ%7CINE000A01000/days/1/',p.get.call_args.args[0]); p.close()
    def test_unavailable_rank(self): self.assertEqual(rank([{'symbol':'ERR','status':'Data unavailable'}])[0]['symbol'],'ERR')

if __name__=='__main__': unittest.main()
