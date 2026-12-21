from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
from mrams_parquet_reader import read
R=Path(__file__).resolve().parent
D=pd.read_csv(R/'mrams_failure_candidate_ledger.csv',parse_dates=['signal_week','entry_session']); X=pd.read_csv(R/'mrams_setup_weakness_ledger.csv');assert np.array_equal(D.candidate_id,X.candidate_id)
syms=np.sort(D.symbol.unique());cols='date symbol series isin open high low close volume turnover adj_factor_cumulative'.split();idx=pd.DatetimeIndex(pd.read_csv(R/'mrams_regime_weekly_scores.csv').signal_week);s=pd.read_csv(R/'mrams_regime_weekly_scores.csv').partial_score.to_numpy()
cache=R/'mrams_52w_replay_cache.npz'
if not cache.exists():
 daily=[];cals=[]
 for y in range(2010,2027):
  f=R/(f'nse_{y}(1).parquet' if y in (2024,2025) else f'nse_{y}.parquet');d=read(f,cols);d['date']=pd.to_datetime(d.date,unit='D');good=(d.series=='EQ') & d['isin'].str.startswith('INE',na=False)&(d[['open','high','low','close','adj_factor_cumulative']]>0).all(axis=1)&(d.high>=d[['open','close','low']].max(axis=1))&(d.low<=d[['open','close']].min(axis=1))&(d.volume>0)&(d.turnover>0);d.loc[(d['isin']=='INE199A01012')&(d.symbol=='PGHL'),'symbol']='MERCK';d=d[good].sort_values(['symbol','date']).drop_duplicates(['symbol','date']);cals.extend(d.date.unique());d=d[d.symbol.isin(syms)].copy()
  for c in ['open','high','low','close']:d[c]*=d.adj_factor_cumulative
  daily.append(d[['date','symbol','open','high','low','close']]);print('decoded',y,len(d),flush=True)
 cal=pd.DatetimeIndex(sorted(set(cals)));d=pd.concat(daily,ignore_index=True);del daily;op,hi,lo,cl=[d.pivot(index='date',columns='symbol',values=c).reindex(index=cal,columns=syms).to_numpy() for c in ['open','high','low','close']];del d
 mark=pd.DataFrame(cl).ffill().to_numpy();lastobs=np.maximum.accumulate(np.where(np.isfinite(cl),np.arange(len(cal))[:,None],-100000),axis=0);mark=np.where(np.arange(len(cal))[:,None]-lastobs>20,0,mark);del lastobs
 np.savez(cache,op=op,hi=hi,lo=lo,cl=cl,mark=mark,cal=cal.to_numpy(),symbols=syms.astype(str))
else:
 z=np.load(cache);op,hi,lo,cl,mark=[z[x] for x in ['op','hi','lo','cl','mark']];cal=pd.DatetimeIndex(z['cal']);assert np.array_equal(syms,z['symbols'])
weeki=idx.searchsorted(cal,side='left')-1;dates=cal.to_numpy(dtype='datetime64[D]').astype(np.int64);wi=idx.get_indexer(D.signal_week);k=pd.Index(syms).get_indexer(D.symbol);di=cal.searchsorted(D.signal_week,side='right');assert np.array_equal(cal[di],D.entry_session);e=D[['engine_0','engine_1','engine_2','engine_3']].to_numpy().argmax(axis=1);H=e==3
C=pd.DataFrame(cl,index=cal).resample('W-FRI').last().reindex(idx);av=D.atr_pct.to_numpy()*C.to_numpy()[wi,k];assert np.isfinite(av).all();mi=list(syms).index('TATACOFFEE');md=int(np.datetime64('2023-12-29','D').astype(int));base=np.arange(len(D));rank=D.groupby('signal_week').momentum.rank(pct=True).to_numpy()
audit=(R/'mrams_failure_audit.py').read_text();src=audit[audit.index('src=(R/'):audit.index('week=cal.to_period')];exec(src.replace('exec(src)',''))
src=src.replace('mergeday,cost):','mergeday,cost,hstop,hhold,htrail,htrigger):').replace('dates[entry[k]]+hold','dates[entry[k]]+(hhold if eng[k]==3 else hold)').replace('o*(1-stop_pct)','o*(1-(hstop if e==3 else stop_pct))');src=src.replace('if eng[k]==0:stop[k]=max(stop[k],peak[k]-atr_mult*atr0[k])','if eng[k]==0:stop[k]=max(stop[k],peak[k]-atr_mult*atr0[k])\n   if eng[k]==3 and htrail>0 and peak[k]>=amt[k]/qty[k]*(1+htrigger):stop[k]=max(stop[k],peak[k]*(1-htrail))');exec(src)
configs={}
def add(n,rej=None,bonus=None,stop=.10,hold=182,trail=0.,trigger=.30):configs[n]=(np.ones(len(D),bool) if rej is None else ~np.asarray(rej),rank if bonus is None else rank+np.asarray(bonus),stop,hold,trail,trigger,bonus is None)
add('control');add('H_only',~H)
for q in [.20,.225,.25,.275]:add(f'ext_{q}',H&(D.extension30>q));add(f'repeat_ext_{q}',H&(X.prior4_high52>=1)&(D.extension30>q))
for q in [.02,.03,.04,.05,.07]:add(f'pivot_close_{q}',H&(D.pivot_extension>q))
for q in [.06,.08,.10]:add(f'atr_cap_{q}',H&(D.atr_pct>q))
for q in [.55,.60,.65]:add(f'breadth_close_{q}',H&(D.breadth<q)&(D.close_strength<.55))
for q in [.08,.10,.12,.15]:add(f'base_depth4_{q}',H&(D.depth4>q))
for q in [.4,.55,.7]:add(f'close_strength_{q}',H&(D.close_strength<q))
for q in [.75,1.,1.25]:add(f'contraction_{q}',H&(D.contraction>q))
for q in [.08,.09,.11,.12,.13,.15]:add(f'stop_{q}',stop=q)
for q in [126,150,168,196,210,252]:add(f'hold_{q}',hold=q)
for t in [.20,.30,.50]:
 for tr in [.12,.18,.25]:add(f'trail_{t}_{tr}',trail=tr,trigger=t)
for q in [.05,.10,.20]:
 add(f'penalty_ext_{q}',bonus=-q*(H&(X.prior4_high52>=1)&(D.extension30>.25)))
 add(f'penalty_weak_{q}',bonus=-q*(H&(D.breadth<.60)&(D.close_strength<.55)))
for st in [.09,.10,.11,.12]:
 for h in [150,182,210]:add(f'joint_{st}_{h}',H&(X.prior4_high52>=1)&(D.extension30>.25),stop=st,hold=h)
rows=[];events=[];trades=[];curves=[];periods={'continuous':('2011-01-01','2026-11-30'),'stress_fresh':('2024-10-01','2026-06-30'),'early_fresh':('2011-01-01','2018-12-31'),'mid_fresh':('2019-01-01','2023-12-31'),'recent_fresh':('2024-01-01','2026-11-30')};slices={'stress':('2024-10-01','2026-06-30'),'2015-16':('2015-01-01','2016-12-31'),'2018-19':('2018-01-01','2019-12-31'),'2022':('2022-01-01','2022-12-31'),'covid_crash':('2020-01-01','2020-03-31'),'covid_recovery':('2020-04-01','2020-12-31')}
def stats(q):return (100*(q[-1]/q[0]-1),100*(q/np.maximum.accumulate(q)-1).min())
for name,(keep,rk,st,h,tr,t,original_order) in configs.items():
 ids=base[keep];ids=ids if original_order else ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
 for pn,(start,end) in periods.items():
  a=cal.searchsorted(start);b=cal.searchsorted(end,side='right');cv,ex,n,closed,turn,forced,logs=simlog(op,hi,lo,cl,mark,weeki,dates,s,off,wi[ids],k[ids],e[ids],av[ids],a,b,False,182,26,.10,3.,.30,5.,2.5,np.array([.25,.5,.75,1.]),.1,.4,mi,md,.003,st,h,tr,t);q=np.r_[1e5,cv];ret,dd=stats(q);ll=pd.DataFrame(logs,columns=['candidate_id','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);ll.candidate_id=ids[ll.candidate_id.astype(int)];ll['engine']=D.engine.to_numpy()[ll.candidate_id];hh=ll[ll.engine=='52-week high'];hc=hh.net_return.notna();rows.append(dict(model=name,period=pn,ret=ret,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),dd=dd,entries=n,high_entries=len(hh),high_closed=hc.sum(),high_loss_stops=((hh.exit_code==0)&(hh.net_return<0)).sum(),high_mean=100*hh.net_return.mean(),high_win_pct=100*(hh.net_return[hc]>0).mean(),exposure=ex.mean()*100))
  if pn=='continuous':
   eq=pd.Series(cv,index=cal[a:b]);curves.append(pd.DataFrame(dict(model=name,date=eq.index,equity=eq.values)));ll['model']=name;ll['symbol']=D.symbol.to_numpy()[ll.candidate_id];ll['entry_date']=cal[ll.entry_i.astype(int)];ll['exit_date']=pd.to_datetime(np.where(ll.exit_i.notna(),cal.to_numpy()[ll.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));trades.append(ll)
   for label,(ss,ee) in slices.items():
    qq=np.r_[eq.loc[eq.index<pd.Timestamp(ss)].iloc[-1],eq.loc[ss:ee]];r,dd=stats(qq);rows.append(dict(model=name,period=label,ret=r,dd=dd))
 valid=H&D.gate_permitted&D.failure_40d.notna();a=valid&keep;b=valid&~keep;events.append(dict(model=name,n=a.sum(),rejected=b.sum(),retained_fail_pct=100*D.failure_40d[a].mean(),rejected_fail_pct=100*D.failure_40d[b].mean(),winners_rejected=(b&(D.mfe_40d>=.30)).sum()))
 print(name, next(x for x in rows if x['model']==name and x['period']=='continuous'),flush=True)
res=pd.DataFrame(rows);res.to_csv(R/'mrams_52w_backtests.csv',index=False);pd.DataFrame(events).to_csv(R/'mrams_52w_events.csv',index=False);pd.concat(trades).to_csv(R/'mrams_52w_trades.csv.gz',index=False,compression='gzip');pd.concat(curves).to_csv(R/'mrams_52w_equity.csv.gz',index=False,compression='gzip');print('DONE',len(configs),len(configs)*len(periods),flush=True)
