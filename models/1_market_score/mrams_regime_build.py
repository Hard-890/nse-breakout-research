from pathlib import Path
import os,gc
import numpy as np,pandas as pd
from numba import njit
from mrams_parquet_reader import read
from mrams_market_health import score_market
R=Path(__file__).resolve().parent;os.chdir(R)
source=(R/'stage2_experiment2.py').read_text().split('# Daily execution with actual')[0]
source=source.replace("sorted(glob.glob('/mnt/data/nse_20*.parquet'))", "[str(R/(f'nse_{y}(1).parquet' if y in (2024,2025) else f'nse_{y}.parquet')) for y in range(2010,2027)]")
source=source.replace(' d=d[good].sort_values'," d.loc[(d['isin']=='INE199A01012') & (d.symbol=='PGHL'),'symbol']='MERCK';d=d[good].sort_values")
a=source.index('first=br&');b=source.index('# Extra entry engines')
source=source[:a]+'''valid=liquid&MRS.notna()&e26.notna()&vc.notna()
strategies={'V4 early watch':valid&pre&emerging&prevweak&(rsh>=.95)&(e13>0)&(vc<=.85)&(dist<=.20),'Weinstein proxy':valid&br&trend&(rv>=2)&(MRS>0)&(dist<=.25)}
'''+source[b:]
a=source.index('retest=valid&');b=source.index('mom=',a);source=source[:a]+source[b:]
a=source.index('strategies.update');source=source[:a]+'''strategies.update({'52W high':valid&trend&(C>high52)&(dist<=.3),'VCP proxy':vcp})
'''
source=source.replace('from pqread import read','from mrams_parquet_reader import read')
exec(source)
pd.DataFrame(audit,columns=['file','rows','clean_eq','duplicates','first','last','max_adj_error']).to_csv(R/'mrams_extended_data_audit.csv',index=False)
old=pd.read_csv(R/'stage2_exp3_market_features.csv',parse_dates=['signal_week']).set_index('signal_week')
eligible=liquid&ma.notna(); breadth=((C>ma)&eligible).sum(axis=1)/eligible.sum(axis=1)
proxy=B;bm=proxy.rolling(30).mean();pr=proxy.pct_change();m=pd.DataFrame({'breadth':breadth,'delta':breadth-breadth.shift(4),'proxy':proxy,'proxy_above':proxy>bm,'proxy_slope':bm/bm.shift(4)-1,'vol':pr.rolling(8).std()*np.sqrt(52),'eligible':eligible.sum(axis=1)})
for n in [4,6,8,10,12,13,20,26]:
 v=pr.rolling(n).std()*np.sqrt(52);print('vol candidate',n,(v.reindex(old.index)-old.vol).abs().median(),flush=True)
# Compare definitions to archived values on unchanged years only, not portfolio returns.
ref=old.loc['2019-03-01':'2023-12-29']
def mae(x,y):return (x.reindex(y.index)-y).abs().mean()
# Net highs: compare intraperiod highs/lows, closes, and denominator.
opts=[]
for n in [52]:
 for kind,ph,pl,nh,nl in [('hhll',H,L,H.shift().rolling(n).max(),L.shift().rolling(n).min()),('closehl',C,C,H.shift().rolling(n).max(),L.shift().rolling(n).min()),('closeclose',C,C,C.shift().rolling(n).max(),C.shift().rolling(n).min())]:
  for universe in [liquid,eligible]:
   eh=universe&nh.notna()&nl.notna()
   for eq in [False,True]:
    count=(eh&((ph>=nh) if eq else (ph>nh))).sum(axis=1)-(eh&((pl<=nl) if eq else (pl<nl))).sum(axis=1)
    for den in [eh.sum(axis=1),universe.sum(axis=1)]:
     x=count/den;opts.append((mae(x,ref.net_highs),kind,eq,x))
opts.sort(key=lambda t:t[0]);print('net highs best',[(v[0],v[1],v[2]) for v in opts[:3]],flush=True);m['net_highs']=opts[0][3]
# Matured cohorts count search: eligible raw 12/20/32-week breakout, with/without crossing, confirmed trend or not.
opt=[]
for n in [4,8,12,13,20,26,32,52]:
 p=H.shift().rolling(n).max()
 for typ,raw in [('raw',eligible&(C>p)),('cross',eligible&(C>p)&(C.shift()<=p)),('trend',eligible&trend&(C>p)),('trendcross',eligible&trend&(C>p)&(C.shift()<=p)),('high',eligible&(H>p))]:
  for lag in [2,3,4]:
   cohort=raw.shift(lag,fill_value=False)&C.notna();cnt=cohort.sum(axis=1)
   for roll in [4,5,6,7,8,9,10,12]:
    ct=cnt.rolling(roll,min_periods=1).sum();opt.append((mae(ct,ref.matured),n,typ,lag,roll,ct))
opt.sort(key=lambda t:t[0]);print('matured best',[(v[0],v[1:5]) for v in opt[:10]],flush=True)
_,n,typ,lag,roll,ct=opt[0];p=H.shift().rolling(n).max();raw={'raw':eligible&(C>p),'cross':eligible&(C>p)&(C.shift()<=p),'trend':eligible&trend&(C>p),'trendcross':eligible&trend&(C>p)&(C.shift()<=p),'high':eligible&(H>p)}[typ];cohort=raw.shift(lag,fill_value=False)&C.notna();opts=[]
for vname,baseline in [('pivot',p.shift(lag)),('close',C.shift(lag)),('high',H.shift(lag))]:
 for drop in [0,.02,.03,.05,.07,.1]:
  for price in ['close','low']:
   q=C if price=='close' else L
   f=(cohort&(q<baseline*(1-drop))).sum(axis=1).rolling(roll,min_periods=1).sum()/ct.replace(0,np.nan)
   opts.append((mae(f,ref.failure),vname,drop,price,f))
opts.sort(key=lambda t:t[0]);print('failure best',[(v[0],v[1:4]) for v in opts[:5]],flush=True);m['matured']=ct;m['failure']=opts[0][4].where(ct>=20)
m['vol80']=m.vol.rolling(52,min_periods=26).quantile(.8)
for c in ['breadth','delta','proxy_slope','vol','vol80','failure','matured','net_highs','eligible']:
 a=m[c].reindex(old.index);b=old[c];print('feature diff',c,float((a-b).abs().median()),'corr',a.corr(b),flush=True)
m.to_csv(R/'mrams_extended_market_features_reconstructed.csv',index_label='signal_week')
keys=['V4 early watch','VCP proxy','Weinstein proxy','52W high'];atr=(tr*C.shift()).rolling(13).mean();eng=np.full(C.shape,-1,np.int8)
for j,key in enumerate(keys):eng[(eng<0)&strategies[key].to_numpy()]=j
window=(idx>=pd.Timestamp('2011-01-01'))&(idx<=pd.Timestamp('2026-11-27'));good=(eng>=0)&np.isfinite(atr.to_numpy())&np.isfinite(rank.to_numpy())&window[:,None]
symbols=C.columns[good.any(axis=0)].tolist();colids=C.columns.get_indexer(symbols);print('universe',len(symbols),'events',good.sum(),flush=True)
d=pd.concat(daily,ignore_index=True);del daily;cal=pd.DatetimeIndex(sorted(d.date.unique()));d=d[d.symbol.isin(symbols)];pan=[d.pivot(index='date',columns='symbol',values=k).reindex(index=cal,columns=symbols).to_numpy() for k in ['open','high','low','close']];del d;gc.collect()
op,hi,lo,cl=pan;mark=pd.DataFrame(cl).ffill().to_numpy();lastobs=np.maximum.accumulate(np.where(np.isfinite(cl),np.arange(len(cal))[:,None],-100000),axis=0);mark=np.where(np.arange(len(cal))[:,None]-lastobs>20,0,mark);del lastobs
weeki=idx.searchsorted(cal,side='left')-1;dates=cal.to_numpy(dtype='datetime64[D]').astype(np.int64);mergeidx=symbols.index('TATACOFFEE') if 'TATACOFFEE' in symbols else -1;mergeday=int(np.datetime64('2023-12-29','D').astype(int));atrs=atr.to_numpy()[:,colids];ranks=rank.to_numpy()[:,colids];eng=eng[:,colids];good=good[:,colids]
wi,k=np.where(good);di=cal.searchsorted(idx[wi],side='right');order=np.lexsort((k,-ranks[wi,k],di));wi,k,di=wi[order],k[order],di[order];cand=(np.searchsorted(di,np.arange(len(cal)+1)).astype(np.int64),wi.astype(np.int64),k.astype(np.int64),eng[wi,k].astype(np.int64),atrs[wi,k]);
np.savez(R/'mrams_extended_sim_inputs.npz',op=op,hi=hi,lo=lo,cl=cl,mark=mark,weeki=weeki,dates=dates,idx=idx.to_numpy(),cal=cal.to_numpy(),symbols=np.array(symbols),mergeidx=mergeidx,mergeday=mergeday,offset=cand[0],wi=cand[1],k=cand[2],e=cand[3],av=cand[4]);print('CACHE DONE',flush=True)
