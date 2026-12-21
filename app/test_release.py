import unittest
from datetime import date,timedelta
import pandas as pd
from unittest.mock import patch,Mock
from daily import *
from validation import outcome,profile
from portfolio import simulate
from webhook import parse_payload

class ConsolidatedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.end=date(2026,12,11); cls.f,cls.m=demo_universe(cls.end); cls.d=demo(cls.end)
    def test_broad_scan(self):
        rows,m,s=pipeline(self.f,self.m,self.end,DEFAULT); self.assertEqual(len(rows),60); self.assertAlmostEqual(m['S'],7.77676572145); self.assertEqual(len(s),4)
    def test_missing_market(self):
        rows,m,s=pipeline(self.d,{},self.end,DEFAULT); self.assertIsNone(m['S']); self.assertEqual(next(a for a in rows if a['symbol']=='DEMO_FRESH')['research_status'],'Market blocked')
    def test_extension(self):
        r=scan_stock(self.d['DEMO_EXTENDED'],self.end,'DEMO_EXTENDED',DEFAULT); self.assertEqual(r['status'],'Extended — wait')
    def test_strict_settings(self):
        cfg={**DEFAULT,'max_pivot_extension_pct':3}; a=scan_stock(self.d['DEMO_FRESH'],self.end,'DEMO_FRESH',cfg); self.assertEqual(a['status'],'Extended — wait')
    def test_fundamentals(self):
        def hist(a,b): return [{'period':'Mar 2026','value':a},{'period':'Mar 2025','value':b}]
        f=parse_fundamentals({'income_statement':[{'category':'revenue','history':hist(120,100)},{'category':'net_profit','history':hist(24,20)}]},[{'name':'ROCE','company_value':'20%'}],{'cash_flow':[{'category':'operating','history':hist(30,25)}]}); self.assertAlmostEqual(f['sales_growth_pct'],20); self.assertEqual(fundamental_status(f,'Industrial'),'Growth checks passed (partial)'); self.assertIn('specialist',fundamental_status(f,'Financial Services'))
    def test_missing_fundamentals(self):
        self.assertEqual(fundamental_status({},'Industrial'),'Incomplete fundamentals')
    def test_webhook(self): self.assertEqual(parse_payload({'stocks':'TCS,INFY,TCS'}),['TCS','INFY'])
    def test_membership(self):
        m=membership(pd.DataFrame({'Symbol':list(self.m),'Industry':list(self.m.values())})); self.assertEqual(len(m),60); self.assertIn('isin',m)
    def test_future_outcome(self):
        self.assertEqual(outcome(self.d['DEMO_FRESH'],self.end,self.end,DEFAULT)['state'],'Awaiting next session'); self.assertEqual(profile(self.d['DEMO_FRESH'],self.end,DEFAULT)['completed_episodes'],0)
    def test_stop_first(self):
        f=pd.DataFrame({'date':['2026-12-14'],'open':[100],'high':[135],'low':[85],'close':[110],'volume':[100]}); r=outcome(f,self.end,date(2026,12,14),DEFAULT); self.assertAlmostEqual(r['net_return_pct'],-10.3)
    def test_portfolio_blocked(self):
        eq,tr,s,stats=simulate(self.d,{},self.end-timedelta(days=7),self.end,DEFAULT); self.assertEqual(stats['return_pct'],0); self.assertTrue(tr.empty)
    def test_portfolio_exec(self):
        # Mock deterministic Friday signal; check next-open order timing and no future fills.
        f=pd.DataFrame({'date':['2026-12-11','2026-12-14','2026-12-15'],'open':[100,101,102],'high':[102,103,104],'low':[99,100,101],'close':[100,102,103],'volume':[100]*3});
        signal={'symbol':'X','research_status':'52W breakout — research','signal_week':'2026-12-11','entry_pivot':100,'entry_ceiling':107}
        with patch('portfolio.pipeline',return_value=([signal],{'S':8,'R':8},pd.DataFrame())):
            eq,tr,s,stats=simulate({'X':f},{'X':'x'},self.end,date(2026,12,15),DEFAULT)
        self.assertEqual(eq.positions.iloc[0],0); self.assertEqual(eq.positions.iloc[1],1); self.assertGreater(eq.equity.iloc[-1],100000)
    def test_mock_fundamentals_route(self):
        c=Live('demo'); c.get=Mock(side_effect=[{'data':{'income_statement':[]}},{'data':[]},{'data':{'cash_flow':[]}}]); f=c.fundamentals('INE002A01018'); self.assertIsNone(f['roce_pct']); self.assertEqual(c.get.call_count,3); c.close()
    def test_mock_history(self):
        c=Live('demo'); c.get=Mock(return_value={'data':{'candles':[['2026-12-11T00:00:00+05:30',1,2,1,2,10,0]]}}); f=c.fetch('RELIANCE','INE002A01018',self.end); self.assertEqual(len(f),1); self.assertIn('NSE_EQ%7CINE002A01018',c.get.call_args.args[0]); c.close()
    def test_mock_ai(self):
        response=Mock(status_code=200); response.json.return_value={'output':[{'type':'message','content':[{'type':'output_text','text':'Review','annotations':[{'type':'url_citation','url':'https://example.com'}]}]}]}
        with patch('daily.requests.post',return_value=response) as p:
            text,links=ai_report('test','model',[],self.end); self.assertEqual(text,'Review'); self.assertEqual(len(links),1); self.assertEqual(p.call_args.kwargs['json']['max_tool_calls'],5)
