"""ABMS technical preview. Not the frozen strategy or a trading signal."""
from datetime import date, timedelta
import re
import numpy as np
import pandas as pd

FIELDS=['open','high','low','close','volume']

def symbols(text):
    out=[]
    for x in re.split(r'[\s,;]+',text.upper().strip()):
        x=x.removeprefix('NSE:').removesuffix('.NS')
        if x and x not in out:
            if not re.fullmatch(r'[A-Z0-9&_.-]{1,50}',x):
                raise ValueError(f'Invalid symbol: {x}')
            out.append(x)
    if len(out)>100: raise ValueError('Maximum 100 symbols per run.')
    return out

def clean(frame, asof):
    d=frame.copy(); d.columns=[str(c).strip().lower() for c in d.columns]
    if not {'date',*FIELDS}<=set(d): raise ValueError('Required columns: date, open, high, low, close, volume')
    # Interpret dates in exchange timezone. Naive date strings are exchange dates.
    d['date']=pd.to_datetime(d['date'],errors='raise').map(lambda t: t.tz_convert('Asia/Kolkata').tz_localize(None) if t.tzinfo else t).dt.normalize()
    d=d[d.date<=pd.Timestamp(asof)].sort_values('date')
    if d.empty or d.date.duplicated().any(): raise ValueError('Missing history or duplicate dates')
    d[FIELDS]=d[FIELDS].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(d[FIELDS]).all().all() or (d[['open','high','low','close']]<=0).any().any() or (d.volume<0).any(): raise ValueError('Invalid OHLCV values')
    if ((d.high<d[['open','low','close']].max(axis=1))|(d.low>d[['open','high','close']].min(axis=1))).any(): raise ValueError('Inconsistent OHLC range')
    return d.set_index('date')[FIELDS]

def gate(s=None,r=None):
    for v in (s,r):
        if v is not None and not (0<=v<=10): raise ValueError('MRAMS inputs must be in 0–10')
    if r is not None and r<2.5: return 'Protection cash-call flag',0
    if s is None: return 'Market score missing — entries blocked',0
    if s<5: return 'Market halt',0
    if r is None: return 'Protection score missing — review required',0 # conservative preview overlay
    return 'Manual gate permits research only',25 if s<6 else 50 if s<7 else 75 if s<8 else 100

def assess(frame, asof, symbol):
    d=clean(frame,asof)
    if (pd.Timestamp(asof)-d.index[-1]).days>4: raise ValueError('Latest candle stale (>4 calendar days)')
    if (d.close.pct_change().abs()>0.40).any(): raise ValueError('Large price discontinuity: verify corporate actions/data')
    # Exclude incomplete Friday-labelled week. Holiday-shortened weeks are only
    # considered after Friday, a conservative choice without an exchange calendar.
    w=d.resample('W-FRI').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
    w=w[w.index<=pd.Timestamp(asof)]
    if len(w) and w.index[-1]>d.index[-1] and (pd.Timestamp(asof)-w.index[-1]).days<3:
        w=w.iloc[:-1] # conservatively defer a week with missing Friday candle
    if len(w)<60: raise ValueError('Need at least 60 completed weeks')
    if (w.index.to_series().diff().dropna().dt.days>7).any(): raise ValueError('Missing full weekly bars')
    c=w.close; ma=c.rolling(30).mean(); ma10=c.rolling(10).mean(); slope=100*(ma.iloc[-1]/ma.iloc[-5]-1)
    pivot=float(w.high.iloc[-13:-1].max()); pivot52=float(w.high.iloc[-53:-1].max())
    width=100*(pivot/w.low.iloc[-13:-1].min()-1)
    price=float(d.close.iloc[-1]); wc=float(c.iloc[-1]); ext=100*(wc/ma.iloc[-1]-1); nowext=100*(price/ma.iloc[-1]-1)
    pext=100*(wc/pivot-1); current_p=100*(price/pivot-1)
    volbase=float(w.volume.iloc[-5:-1].mean()); rv=float(w.volume.iloc[-1]/volbase) if volbase>0 else 0
    # Approximate traded value: not raw exchange turnover.
    turn=float((d.close*d.volume).loc[:w.index[-1]].tail(50).mean()/1e7)
    trend=wc>ma.iloc[-1] and slope>0 and ma10.iloc[-1]>ma.iloc[-1] and ma10.iloc[-1]>ma10.iloc[-5]
    pos=float((wc-w.low.iloc[-1])/(w.high.iloc[-1]-w.low.iloc[-1])) if w.high.iloc[-1]>w.low.iloc[-1] else 0
    priorbase=((c<=ma).iloc[-13:-1].sum()>=2 and 100*(ma.iloc[-2]/ma.iloc[-6]-1)<=2)
    ref52=bool(wc>pivot52 and wc>ma.iloc[-1] and slope>0 and ext<=26 and turn>=5 and price>=50 and len(d.loc[w.index[-1]-pd.Timedelta(days=6):w.index[-1]])>=2)
    returns=c.pct_change(); momentum=[]
    for n in [26,52]:
        sd=float(returns.tail(n).std(ddof=0)); momentum.append((wc/c.iloc[-n-1]-1)/sd if sd>0 else np.nan)
    mom=float(np.mean(momentum))
    # New conservative daily-overlay prototype: 7% pivot cap, not reference rule.
    if price<50 or turn<5: status='Rejected: liquidity/price'
    elif nowext>20 or ext>20 or current_p>7 or pext>7: status='Extended — wait'
    elif trend and priorbase and width<=35 and 0<pext<=7 and rv>=2 and pos>=0.55 and 0<=current_p<=7: status='Fresh base breakout — research'
    elif ref52 and 0<=100*(price/pivot52-1)<=7: status='52W breakout — research'
    elif trend and wc>pivot and -5<=current_p<0: status='Retest — watch'
    elif trend and -5<=current_p<=0: status='Near pivot — watch'
    elif trend: status='Uptrend / unconfirmed — watch'
    else: status='No qualifying setup'
    return {'symbol':symbol,'status':status,'last_date':str(d.index[-1].date()),'signal_week':str(w.index[-1].date()),'close':price,'weekly_close':wc,'pivot_12w':pivot,'pivot_52w':pivot52,'ma30':float(ma.iloc[-1]),'ma30_slope_pct':slope,'current_ma_extension_pct':nowext,'weekly_ma_extension_pct':ext,'current_pivot_extension_pct':current_p,'weekly_rel_volume':rv,'base_width_pct':width,'approx_turnover_cr':turn,'momentum_proxy':mom,'reference_52w_proxy':ref52,'prior_base':bool(priorbase),'trend':bool(trend),'weekly_close_strength':pos,'reason':status,'data_quality':'OHLCV checked; adjustment and calendar not certified'}

def rank(rows):
    priority={'Fresh base breakout — research':0,'52W breakout — research':0,'Near pivot — watch':1,'Retest — watch':1,'Uptrend / unconfirmed — watch':2,'Extended — wait':3,'No qualifying setup':4,'Rejected: liquidity/price':5,'Data unavailable':6}
    return sorted(rows,key=lambda r:(priority.get(r['status'],9), -(r.get('momentum_proxy') if np.isfinite(r.get('momentum_proxy',np.nan)) else -np.inf),r['symbol']))

def demo(asof=date(2026,12,11)):
    end=pd.Timestamp(asof); days=pd.bdate_range(end=end,periods=400); rng=np.random.default_rng(9)
    frames={}
    for name,final in [('DEMO_FRESH',105),('DEMO_NEAR',97.5),('DEMO_EXTENDED',145),('DEMO_WEAK',75)]:
        # Sideways base near 95, modest uptrend, then final week spike.
        p=np.interp(np.arange(400),[0,150,270,350,394,399],[72,85,94,96,98,final])+rng.normal(0,.30,400)
        if name=='DEMO_WEAK': p=np.linspace(110,75,400)+rng.normal(0,.25,400)
        o=p*(1+rng.normal(0,.001,400)); v=np.full(400,1_200_000); v[-5:]=3_000_000
        frames[name]=pd.DataFrame({'date':days,'open':o,'high':np.maximum(o,p)*1.006,'low':np.minimum(o,p)*.994,'close':p,'volume':v})
    return frames
