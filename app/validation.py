"""Experimental shadow trade evaluation; not portfolio CAGR or frozen strategy reproduction."""
import numpy as np
import pandas as pd
from engine import clean
from daily import scan_stock
from market import latest_week

def outcome(frame, signal, cutoff, cfg):
    d=clean(frame,cutoff); after=d.loc[d.index>pd.Timestamp(signal)].iloc[:cfg['max_sessions']]
    if after.empty: return {'state':'Awaiting next session','net_return_pct':None}
    entry=float(after.open.iloc[0]); stop=entry*(1-cfg['stop_pct']/100); target=entry*(1+cfg['target_pct']/100)
    high=low=entry; exit_price=None; reason=None; exit_date=None
    for t,r in after.iterrows():
        if r.open<=stop: exit_price=r.open; reason='Gap stop'
        elif r.open>=target: exit_price=r.open; reason='Gap target'
        elif r.low<=stop: exit_price=stop; reason='Stop (conservative if both touched)'
        elif r.high>=target: exit_price=target; reason='Target'
        if exit_price is not None: exit_date=t; break
        high=max(high,r.high); low=min(low,r.low)
    if exit_price is None and len(after)>=cfg['max_sessions']: exit_price=after.close.iloc[-1]; exit_date=after.index[-1]; reason='Time exit'
    # conservative net return, costs deducted from initial notional
    mark=float(after.close.iloc[-1]); out={'entry_date':str(after.index[0].date()),'entry':entry,'state':'Open' if exit_price is None else 'Closed','exit_date':str(exit_date.date()) if exit_date is not None else None,'exit_reason':reason,'net_return_pct':None if exit_price is None else 100*(exit_price/entry-1)-cfg['round_trip_cost_pct'],'open_mark_pct':100*(mark/entry-1) if exit_price is None else None,'entry_stop':stop,'entry_target':target}
    return out

def replay(frames, start, cutoff, cfg, progress=lambda i,n:None):
    # Individual non-overlapping setup episodes, using only data available at signal.
    rows=[]; total=len(frames)
    for i,(sym,f) in enumerate(frames.items()):
        try:
            d=clean(f,cutoff); next_allowed=pd.Timestamp(start)
            for t in pd.date_range(start,latest_week(cutoff),freq='W-FRI'):
                if t<next_allowed or t>d.index[-1]: continue
                try: a=scan_stock(f,t.date(),sym,cfg)
                except (ValueError,TypeError): continue
                if not a['status'].endswith('— research') or a['signal_week']!=str(t.date()): continue
                o=outcome(f,t,cutoff,cfg); rows.append({'symbol':sym,'signal':str(t.date()),'setup':a['status'],'extension_pct':a['entry_extension_pct'],**o})
                if o['state']!='Closed': break
                next_allowed=pd.Timestamp(o['exit_date'])+pd.Timedelta(weeks=26)
        except (ValueError,TypeError): pass
        progress(i+1,total)
    return pd.DataFrame(rows)

def profile(frame, asof, cfg):
    # Prior single-name breakout episodes, only matured outcomes, experimental.
    d=clean(frame,asof); start=max(d.index[0]+pd.Timedelta(weeks=60),pd.Timestamp(asof)-pd.Timedelta(weeks=104))
    r=replay({'stock':frame},start,asof,cfg)
    if r.empty: return {'completed_episodes':0,'historical_win_pct':None,'historical_median_pct':None}
    v=r.loc[r.state=='Closed','net_return_pct'].dropna(); return {'completed_episodes':len(v),'historical_win_pct':float((v>0).mean()*100) if len(v)>=3 else None,'historical_median_pct':float(v.median()) if len(v)>=3 else None}
