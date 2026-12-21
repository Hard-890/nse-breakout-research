"""MRAMS V1: transparent research score, offline, no API or orders.
External CSV: each row is a weekly snapshot of values actually available by
available_date (not observation date). One row per week; leave unavailable blank.
All score weights and cutoffs are experimental. Missing factors block full gate.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

WEIGHTS={'breadth':2,'trend':1.5,'survival':1,'realized_vol':1,'new_highs':.5,
         'indices':1,'india_vix':1,'oil_fx':1,'global':.5,'flows':.5}
MACRO=['nifty50','nifty500','midcap150','smallcap250','india_vix','brent_usd','usd_inr','dollar_index','us10y','fii_net','dii_net']
def clip(x): return x.clip(0,1)
def ramp(x, lo, hi): return clip((x-lo)/(hi-lo))
def pct(x,n=4): return x/x.shift(n)-1

def policy(score):
    if pd.isna(score): return 'DATA HOLD',0.0
    if score<2.5: return 'CASH CALL',0.0
    if score<5: return 'HALT NEW',0.0
    if score<6: return 'CAUTIOUS',.25
    if score<7: return 'IMPROVING',.50
    if score<8: return 'FAVOURABLE',.75
    return 'FULL',1.0

def score_market(m, external=None):
    m=m.copy().sort_index(); s=pd.DataFrame(index=m.index)
    # Two independent breadth sub-scores: level, and 4-week change in percentage points.
    s['breadth']=ramp(m.breadth,.2,.7)+ramp(m.delta,-.15,.15)
    bm=m.proxy.rolling(30,min_periods=30).mean()
    s['trend']=.75*ramp(m.proxy/bm-1,-.08,.08)+.75*ramp(m.proxy_slope,-.04,.04)
    s['survival']=1-ramp(m.failure,.20,.65)
    s['realized_vol']=1-ramp(m.vol/m.vol80,.6,1.6)
    s['new_highs']=.5*ramp(m.net_highs,-.15,.15)
    for k in ['indices','india_vix','oil_fx','global','flows']: s[k]=np.nan
    if external is not None:
        ex=external.copy().sort_index()
        if ex.index.has_duplicates: raise ValueError('Duplicate available_date')
        # Each input is a complete weekly point-in-time snapshot, including 1-week net flow totals.
        # Do not carry missing fields forward or use the next week. Snapshots max age 7 days.
        x=ex.reindex(m.index,method='ffill',tolerance=pd.Timedelta(days=7))
        # Reject repeated snapshots across weeks; each weekly flow should be counted once.
        dates=pd.Series(ex.index,index=ex.index).reindex(m.index,method='ffill',tolerance=pd.Timedelta(days=7))
        x=x.mask(dates.eq(dates.shift()),axis=0)
        x=x.reindex(columns=MACRO).apply(pd.to_numeric,errors='coerce')
        for c in MACRO[:-2]: x[c]=x[c].where(x[c]>0) if c!='us10y' else x[c]
        ix=x[['nifty50','nifty500','midcap150','smallcap250']]; ma=ix.rolling(13,min_periods=13).mean()
        fraction=(ix>ma).mean(axis=1).where(ix.notna().all(axis=1)&ma.notna().all(axis=1))
        exr=(pct(x.midcap150)+pct(x.smallcap250))/2-pct(x.nifty50)
        s['indices']=.5*fraction+.5*ramp(exr,-.08,.08)
        # Percentile of VIX against trailing 52 observations including current one; no future data.
        rank=x.india_vix.rolling(52,min_periods=26).apply(lambda z: np.mean(z[np.isfinite(z)]<=z[-1]) if np.isfinite(z[-1]) else np.nan,raw=True)
        s['india_vix']=.6*(1-rank)+.4*(1-ramp(pct(x.india_vix),-.15,.30))
        oil=x.brent_usd*x.usd_inr
        s['oil_fx']=.65*(1-ramp(pct(oil),-.10,.15))+.35*(1-ramp(pct(x.usd_inr),-.02,.04))
        s['global']=.25*(1-ramp(pct(x.dollar_index),-.03,.05))+.25*(1-ramp(x.us10y-x.us10y.shift(4),-.25,.50))
        # Flows are weekly net INR crore. Compare 4-week net to trailing 52-week weekly gross absolute proxy.
        f=x.fii_net; d=x.dii_net; scale=(f.abs()+d.abs()).rolling(52,min_periods=26).mean()*4
        s['flows']=.25*ramp(f.rolling(4).sum()/scale.replace(0,np.nan),-.6,.6)+.25*ramp((f+d).rolling(4).sum()/scale.replace(0,np.nan),-.6,.6)
    w=pd.Series(WEIGHTS); coverage=s.notna().mul(w,axis=1).sum(axis=1)
    raw=s.sum(axis=1,min_count=1); internal=s[list(WEIGHTS)[:5]]
    partial=(internal.sum(axis=1,min_count=5)*10/6).clip(0,10)
    full=raw.where(np.isclose(coverage,10)).clip(0,10)
    # Full gate deliberately fails closed; only explicitly named research proxy is allowed to gate historical tests.
    result=s.add_prefix('points_');result['coverage_points']=coverage;result['partial_score']=partial;result['full_score']=full
    for col in ['partial_score','full_score']:
        result[col+'_action']=[policy(v)[0] for v in result[col]]
        result[col+'_new_exposure_cap']=[policy(v)[1] for v in result[col]]
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--market',default='stage2_exp3_market_features.csv');p.add_argument('--macro');p.add_argument('--out',default='mrams_market_scores.csv');a=p.parse_args()
    m=pd.read_csv(a.market,parse_dates=['signal_week']).set_index('signal_week')
    ex=pd.read_csv(a.macro,parse_dates=['available_date']).set_index('available_date') if a.macro else None
    result=score_market(m,ex);result.to_csv(a.out);print(result.tail(1).T.to_string(header=False))
if __name__=='__main__':main()
