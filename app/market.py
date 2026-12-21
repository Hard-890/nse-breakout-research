"""MRAMS equations from 6 Dec 2026 operating specification; raw feature proxies NEW.
No live trading, no certification of universe membership or adjusted data.
"""
import numpy as np
import pandas as pd
from engine import clean, gate


def ramp(x,a,b): return float(np.clip((x-a)/(b-a),0,1))

def score(breadth,delta,proxy_above_pct,proxy_slope,vol,vol80,failure,net_highs,return4):
    v=np.array([breadth,delta,proxy_above_pct,proxy_slope,vol,vol80,failure,net_highs,return4],float)
    if not np.isfinite(v).all(): raise ValueError('Missing or nonfinite market feature; score blocked')
    if not (0<=breadth<=1 and -1<=delta<=1 and 0<=failure<=1 and -1<=net_highs<=1 and vol>=0 and vol80>0 and proxy_above_pct>-1 and proxy_slope>-1 and return4>-1): raise ValueError('Market features out of bounds; returns must be decimals')
    parts={'breadth':ramp(breadth,.20,.70)+ramp(delta,-.15,.15),'trend':.75*ramp(proxy_above_pct,-.08,.08)+.75*ramp(proxy_slope,-.04,.04),'breakout_survival':1-ramp(failure,.20,.65),'volatility':1-ramp(vol/vol80,.6,1.6),'net_new_highs':.5*ramp(net_highs,-.15,.15)}
    S=10/6*sum(parts.values()); Q=5*(ramp(delta,-.10,.10)+ramp(return4,-.08,.08)); R=.5*S+.5*Q
    return {'S':min(10,S),'R':min(10,R),'components':parts,'Q':Q}

def latest_week(asof):
    t=pd.Timestamp(asof).normalize(); return t-pd.Timedelta(days=(t.weekday()-4)%7)

def from_features(df,asof):
    """Accept archived-style features; calculate ratios from proxy history, not bool proxy_above."""
    d=df.copy(); d.columns=d.columns.str.strip().str.lower(); required={'signal_week','breadth','delta','proxy','proxy_slope','vol','vol80','failure','net_highs'}
    if not required<=set(d): raise ValueError('Market feature CSV missing '+', '.join(sorted(required-set(d))))
    d['signal_week']=pd.to_datetime(d.signal_week,errors='raise').dt.normalize(); d=d[d.signal_week<=latest_week(asof)].sort_values('signal_week').set_index('signal_week')
    if d.index.has_duplicates or len(d)<34 or d.index[-1]!=latest_week(asof) or not (d.index.weekday==4).all() or not (d.index.to_series().diff().dropna()==pd.Timedelta(days=7)).all(): raise ValueError('Need consecutive Friday features through latest completed week, at least 34 rows')
    d=d.apply(lambda x: pd.to_numeric(x,errors='coerce')); p=d.proxy
    if not np.isfinite(p.tail(34)).all() or (p.tail(34)<=0).any(): raise ValueError('Invalid proxy history')
    x=d.iloc[-1]; ma=p.tail(30).mean(); slope=p.tail(30).mean()/p.iloc[-34:-4].mean()-1
    if not np.isfinite(x.proxy_slope) or abs(x.proxy_slope-slope)>1e-6: raise ValueError('Supplied proxy slope differs from 30-week SMA calculation')
    features=dict(breadth=x.breadth,delta=x.delta,proxy_above_pct=p.iloc[-1]/ma-1,proxy_slope=slope,vol=x.vol,vol80=x.vol80,failure=x.failure,net_highs=x.net_highs,return4=p.iloc[-1]/p.iloc[-5]-1)
    if not np.isfinite(d.breadth.iloc[-5]) or abs(x.delta-(x.breadth-d.breadth.iloc[-5]))>1e-6: raise ValueError('Supplied breadth delta inconsistent with 4-week change')
    return {**score(**features),'features':features,'week':str(d.index[-1].date()),'source':'Imported features — provenance not certified'}

def split_universe(df):
    d=df.copy(); d.columns=d.columns.str.strip().str.lower()
    if not {'symbol','sector'}<=set(d): raise ValueError('Universe CSV requires symbol and sector plus OHLCV')
    if d.symbol.isna().any() or d.sector.isna().any(): raise ValueError('Missing symbol or sector')
    d.symbol=d.symbol.astype(str).str.strip().str.upper(); d.sector=d.sector.astype(str).str.strip()
    if (d.symbol=='').any() or (d.sector=='').any(): raise ValueError('Empty symbol or sector')
    if (d.groupby('symbol').sector.nunique()>1).any(): raise ValueError('Conflicting sector mapping')
    return {s:g for s,g in d.groupby('symbol')},d.groupby('symbol').sector.first().to_dict()

def universe_proxy(frames,mapping,asof):
    """NEW research proxy. Fixed supplied universe; no survivorship-free claim.
    4w vol annualized / trailing 52w 80th percentile; recent matured 52w
    breakouts with close-based 40-session +/-10% barriers.
    """
    end=latest_week(asof); start=end-pd.Timedelta(weeks=109)
    idx=pd.date_range(start,end,freq='W-FRI'); wclose={}; whigh={}; wlow={}; daily={}; errors={}
    for sym,frame in frames.items():
        try:
            d=clean(frame,end.date()); w=d.resample('W-FRI').agg({'close':'last','high':'max','low':'min'}).reindex(idx)
            if w.isna().any().any() or (end-d.index[-1]).days>0: raise ValueError('110 complete Friday-labelled weeks required; holiday weeks deferred')
            if (d.close.pct_change().abs()>.40).any(): raise ValueError('Large price discontinuity')
            wclose[sym]=w.close; whigh[sym]=w.high; wlow[sym]=w.low; daily[sym]=d
        except (ValueError,TypeError) as e: errors[sym]=str(e)
    n=len(wclose); coverage=n/len(frames) if frames else 0
    if n<30 or coverage<.90: raise ValueError(f'Broad-universe proxy blocked: {n}/{len(frames)} usable stocks; need >=30 and >=90% coverage; scanner shortlist is not a market universe')
    c=pd.DataFrame(wclose); h=pd.DataFrame(whigh); l=pd.DataFrame(wlow); ma=c.rolling(30).mean(); b=(c>ma).mean(axis=1)
    ret=c.pct_change(); p=(1+ret.mean(axis=1).fillna(0)).cumprod(); pma=p.rolling(30).mean(); vr=p.pct_change().rolling(4).std(ddof=1)*np.sqrt(52); v80=vr.iloc[-53:-1].quantile(.8)
    hi=h.shift(1).rolling(52).max(); lo=l.shift(1).rolling(52).min(); net=float(((c.iloc[-1]>hi.iloc[-1]).sum()-(c.iloc[-1]<lo.iloc[-1]).sum())/n)
    # Only mature events from preceding 26 weeks, use next session close as proxy fill.
    events=0; fails=0
    for sym in c:
        d=daily[sym]; flag=(c[sym]>hi[sym]) & (c[sym]>ma[sym])
        for t in flag.iloc[-27:-1].index[flag.iloc[-27:-1]]:
            after=d.close.loc[d.index>t].iloc[:41]
            if len(after)<41: continue
            path=after.iloc[1:]/after.iloc[0]-1; down=np.flatnonzero(path.to_numpy()<=-.10); up=np.flatnonzero(path.to_numpy()>=.10)
            events+=1; fails+=int(len(down)>0 and (not len(up) or down[0]<up[0]))
    f=dict(breadth=float(b.iloc[-1]),delta=float(b.iloc[-1]-b.iloc[-5]),proxy_above_pct=float(p.iloc[-1]/pma.iloc[-1]-1),proxy_slope=float(pma.iloc[-1]/pma.iloc[-5]-1),vol=float(vr.iloc[-1]),vol80=float(v80),failure=fails/events if events>=20 else np.nan,net_highs=net,return4=float(p.iloc[-1]/p.iloc[-5]-1))
    market={'features':f,'week':str(end.date()),'source':'Experimental broad-universe MRAMS proxy','coverage':coverage,'eligible':n,'total':len(frames),'matured':events,'excluded':errors}
    try: market.update(score(**f))
    except ValueError as e: market.update(S=None,R=None,error=str(e)+f' (matured events: {events}, minimum 20)')
    rows=[]
    for sector in sorted(set(mapping.values())):
        expected=[s for s in frames if mapping.get(s)==sector]; names=[s for s in expected if s in c]
        if len(names)<3 or len(names)/len(expected)<.9: continue
        sp=(1+ret[names].mean(axis=1).fillna(0)).cumprod(); sb=(c[names]>ma[names]).mean(axis=1)
        rs4=(sp.iloc[-1]/sp.iloc[-5])/(p.iloc[-1]/p.iloc[-5])-1; rs13=(sp.iloc[-1]/sp.iloc[-14])/(p.iloc[-1]/p.iloc[-14])-1; delta=sb.iloc[-1]-sb.iloc[-5]
        # proposed 0–100 technical-only proxy; not full SRMF
        value=100*(.35*ramp(rs4,-.06,.06)+.25*ramp(rs13,-.15,.15)+.25*ramp(sb.iloc[-1],.2,.8)+.15*ramp(delta,-.2,.2))
        rows.append(dict(sector=sector,sector_proxy_score=value,relative_4w_pct=100*rs4,relative_13w_pct=100*rs13,breadth_pct=100*sb.iloc[-1],breadth_change_pp=100*delta,coverage=len(names)/len(expected),members=len(names)))
    return market,pd.DataFrame(rows).sort_values('sector_proxy_score',ascending=False) if rows else pd.DataFrame(columns=['sector','sector_proxy_score'])

def demo_universe(asof):
    end=latest_week(asof); days=pd.bdate_range(end=end,periods=570); rng=np.random.default_rng(45); frames={}; mapping={}
    for j in range(60):
        group=j//15; name=f'BROAD_{j:02}'; r=rng.normal(.00045+group*.00018,.009,len(days)); r[-100:]+=(group-1.5)*.00065; p=100*np.exp(np.cumsum(r)); o=p*(1+rng.normal(0,.001,len(p)))
        frames[name]=pd.DataFrame(dict(date=days,open=o,high=np.maximum(o,p)*1.004,low=np.minimum(o,p)*.996,close=p,volume=1000000)); mapping[name]=f'Demo sector {group+1}'
    return frames,mapping

def apply_context(rows,market,sectors,mapping):
    g,cap=gate(market.get('S'),market.get('R')); lookup=sectors.set_index('sector').sector_proxy_score.to_dict() if not sectors.empty else {}
    for row in rows:
        sym=row['symbol']; row['sector']=mapping.get(sym,'Unmapped'); row['sector_proxy_score']=lookup.get(row['sector'],np.nan); row['market_gate']=g; row['exposure_cap_pct']=cap
        row['research_status']=('Market blocked' if cap==0 else 'Technical candidate — research only') if row['status'].endswith('— research') else row['status']
    # Sector tie-break only within same technical priority, not a composite score.
    from engine import rank
    base=rank(rows); order={r['symbol']:i for i,r in enumerate(base)}
    priority={s:i for i,s in enumerate(dict.fromkeys(r['status'] for r in base))}
    return sorted(base,key=lambda r:(priority[r['status']],-r['sector_proxy_score'] if np.isfinite(r['sector_proxy_score']) else float('inf'),order[r['symbol']]))
