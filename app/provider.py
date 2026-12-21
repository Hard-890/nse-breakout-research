"""Read-only Upstox API adapter; no order routes or credential persistence."""
from datetime import timedelta
from urllib.parse import quote
import time
import requests
import pandas as pd

class Upstox:
    def __init__(self,token):
        if not token.strip(): raise ValueError('Analytics token required')
        self.s=requests.Session(); self.s.headers.update({'Authorization':'Bearer '+token.strip(),'Accept':'application/json'})
    def get(self,path,params=None):
        for i in range(3):
            try: r=self.s.get('https://api.upstox.com'+path,params=params,timeout=(5,20),allow_redirects=False)
            except requests.RequestException: raise ValueError('Upstox connection failed') from None
            if r.status_code in (429,500,502,503,504) and i<2: time.sleep(2**i); continue
            if r.status_code!=200: raise ValueError(f'Upstox HTTP {r.status_code}; check token/permissions/rate limits')
            body=r.json()
            if body.get('status')!='success': raise ValueError('Upstox returned unsuccessful response')
            return body
        raise ValueError('Upstox unavailable')
    def resolve(self,symbol):
        matches=set(); page=1
        while True:
            b=self.get('/v2/instruments/search',{'query':symbol,'exchanges':'NSE','segments':'EQ','page_number':page,'records':30})
            for x in b.get('data',[]):
                if x.get('segment')=='NSE_EQ' and x.get('trading_symbol','').upper()==symbol and x.get('instrument_type')=='EQ' and x.get('instrument_key','').startswith('NSE_EQ|'): matches.add(x['instrument_key'])
            total=b.get('meta_data',{}).get('page',{}).get('total_pages',1)
            if page>=total: break
            if page>=20: raise ValueError('Instrument search too broad')
            page+=1
        if len(matches)!=1: raise ValueError('No unique NSE EQ match; use exact trading symbol')
        return matches.pop()
    def history(self,symbol,asof):
        k=self.resolve(symbol); start=asof-timedelta(days=850)
        b=self.get(f'/v3/historical-candle/{quote(k,safe="")}/days/1/{asof.isoformat()}/{start.isoformat()}')
        rows=b.get('data',{}).get('candles',[])
        return pd.DataFrame([r[:6] for r in rows],columns=['date','open','high','low','close','volume'])
    def close(self): self.s.close()
