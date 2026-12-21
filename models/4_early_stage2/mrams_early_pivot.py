from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
exec((R/'mrams_52w_research.py').read_text().split('audit=(R/')[0])
E=e==0;start=cal.searchsorted('2011-01-01');end=cal.searchsorted('2026-11-30',side='right')
audit=(R/'mrams_failure_audit.py').read_text();exec(audit[audit.index('src=(R/'):audit.index('week=cal.to_period')])
base_rank=rank-.2*(H&(D.breadth<.60)&(D.close_strength<.55));variants={'control':np.zeros(len(D)),'drop_early':np.zeros(len(D))};rejects={}
for q in [.02,.03,.04,.05,.06]:
 n=f'pivot_filter_{q}';variants[n]=np.zeros(len(D));rejects[n]=E&(D.pivot_extension< -q)
 for w in [.10,.20]:variants[f'pivot_bonus_{q}_{w}']=w*(E&(D.pivot_extension>=-q))
for q in [.55,.65,.75]:
 n=f'close_filter_{q}';variants[n]=np.zeros(len(D));rejects[n]=E&(D.close_strength<q)
 for w in [.10,.20]:variants[f'close_bonus_{q}_{w}']=w*(E&(D.close_strength>=q))
for q in [.03,.05]:
 for c in [.55,.75]:
  n=f'joint_filter_{q}_{c}';variants[n]=np.zeros(len(D));rejects[n]=E&((D.pivot_extension< -q)|(D.close_strength<c));variants[f'joint_bonus_{q}_{c}']=.10*(E&(D.pivot_extension>=-q))+.10*(E&(D.close_strength>=c))
periods={'full':('2011-01-01','2026-11-30'),'stress_fresh':('2024-10-01','2026-06-30'),'2011-18_fresh':('2011-01-01','2018-12-31'),'2019-23_fresh':('2019-01-01','2023-12-31')};out=[];trades=[]
for name,bonus in variants.items():
 for scope in ['all','E_only']:
  if scope=='E_only' and name=='drop_early':continue
  keep=(~H)|(D.extension30.to_numpy()<=.26);keep&=E if scope=='E_only' else True
  if name=='drop_early':keep&=~E
  keep&=~rejects.get(name,np.zeros(len(D),bool))
  ids=np.flatnonzero(keep);rk=base_rank+bonus*E;ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
  for pn,(ss,ee) in periods.items():
   aa=cal.searchsorted(ss);bb=cal.searchsorted(ee,side='right')
   for cost in ([.003,.006] if pn=='full' else [.003]):
    cv,ex,n,closed,turn,forced,logs=simlog(op,hi,lo,cl,mark,weeki,dates,s,off,wi[ids],k[ids],e[ids],av[ids],aa,bb,False,182,26,.10,3.,.30,5.,2.5,np.array([.25,.5,.75,1.]),.1,.4,mi,md,cost);q=np.r_[1e5,cv];t=pd.DataFrame(logs,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);t['candidate_id']=ids[t.r.astype(int)];ec=t[E[t.candidate_id]&t.net_return.notna()];out.append(dict(model=name,scope=scope,period=pn,cost=cost,cagr=100*((q[-1]/q[0])**(365.25/(dates[bb-1]-dates[aa]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),E_closed=len(ec),E_stops=((ec.exit_code==0)&(ec.net_return<0)).sum(),E_win=(ec.net_return>0).sum(),E_big=(ec.net_return>=.30).sum(),E_mean=100*ec.net_return.mean(),final=q[-1]))
    if pn=='full' and cost==.003:
     t['model']=name;t['scope']=scope;t['symbol']=D.symbol.to_numpy()[t.candidate_id];t['engine']=D.engine.to_numpy()[t.candidate_id];t['entry_date']=cal[t.entry_i.astype(int)];trades.append(t);eq=pd.Series(cv,index=cal[aa:bb]);
     for label,ss,ee in [('stress','2024-10-01','2026-06-30'),('2015-16','2015-01-01','2016-12-31'),('2018-19','2018-01-01','2019-12-31'),('2022','2022-01-01','2022-12-31'),('covid_crash','2020-01-01','2020-03-31'),('covid_recovery','2020-04-01','2020-12-31')]:
      x=np.r_[eq.loc[eq.index<pd.Timestamp(ss)].iloc[-1],eq.loc[ss:ee]];out.append(dict(model=name,scope=scope,period=label,cost=cost,ret=100*(x[-1]/x[0]-1),dd=100*(x/np.maximum.accumulate(x)-1).min()))
 print('DONE',name,flush=True)
 pd.DataFrame(out).to_csv(R/'mrams_early_pivot_results.csv',index=False)
pd.concat(trades).to_csv(R/'mrams_early_pivot_trades.csv.gz',index=False);print('COMPLETE',flush=True)
