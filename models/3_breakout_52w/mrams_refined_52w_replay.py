from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
exec((R/'mrams_52w_research.py').read_text().split('audit=(R/')[0])
audit=(R/'mrams_failure_audit.py').read_text();exec(audit[audit.index('src=(R/'):audit.index('week=cal.to_period')])
split=src.replace('def simlog(','def simsplit(').replace('dates,score,offset','dates,score,exit_score,offset').replace('cc=np.isfinite(s) and s<ccall','cc=np.isfinite(exit_score[wi]) and exit_score[wi]<ccall if wi>=0 else False');exec(split)
exec(split.replace('def simsplit(','def simguard(').replace('  j=0\n  while j<na:', '  if cc:cap=0.\n  j=0\n  while j<na:',1))
w=pd.read_csv(R/'mrams_score_weekly_variants.csv',parse_dates=['signal_week']).set_index('signal_week').reindex(idx);assert np.allclose(w.control,s,equal_nan=True)
entry=w['drawdown_blend_0.5'].to_numpy();protect=w['recovery_blend_0.5'].to_numpy()
# Recompute the archived success-learning ranking, with original-gate shadow outcomes.
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
success_src=(R/'mrams_success_twosided.py').read_text()
exec(success_src[success_src.index('L=pd.read_csv'):success_src.index("features=['extension30'")].replace("annual.to_csv(R/'mrams_success_twosided_annual_patterns.csv',index=False)","pass").replace("pd.DataFrame(summary).to_csv(R/'mrams_success_twosided_pattern_summary.csv',index=False)","pass"))
r0=rank-.2*(H&(D.breadth<.6)&(D.close_strength<.55));r1=r0+H*np.clip(2*P[:,3],-.2,.2)
keep=H&(D.extension30.to_numpy()<=.26);lad=np.array([.25,.5,.75,1.]);periods={'full':('2011-01-01','2026-11-30'),'fresh_stress':('2024-10-01','2026-06-30'),'fresh_early':('2011-01-01','2018-12-31'),'fresh_middle':('2019-01-01','2023-12-31'),'fresh_recent':('2024-01-01','2026-11-30')};slices={'2015-16':('2015-01-01','2016-12-31'),'2018-19':('2018-01-01','2019-12-31'),'COVID crash':('2020-01-01','2020-03-31'),'COVID recovery':('2020-04-01','2020-12-31'),'2022':('2022-01-01','2022-12-31'),'stress':('2024-10-01','2026-06-30')}
configs={'original':(s,s,False),'entry':(entry,s,False),'protection':(s,protect,False),'combined':(entry,protect,False),'entry_veto':(entry,s,True),'protection_veto':(s,protect,True),'combined_veto':(entry,protect,True)}
rows=[];annual=[];trades=[];equity=[];reg=[];cols=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']
for ranking,rk in [('fixed',r0),('success',r1)]:
 ids=np.flatnonzero(keep);ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
 for name,(ent,ext,veto) in configs.items():
  for period,(start,end) in periods.items():
   a=cal.searchsorted(start);b=cal.searchsorted(end,side='right')
   for cost in ([.003,.006,.01] if period=='full' else [.003]):
    cv,ex,n,closed,turn,forced,logs=(simguard if veto else simsplit)(op,hi,lo,cl,mark,weeki,dates,ent,ext,off,wi[ids],k[ids],e[ids],av[ids],a,b,False,182,26,.10,3.,.30,5.,2.5,lad,.1,.4,mi,md,cost)
    t=pd.DataFrame(logs,columns=cols);t['candidate_id']=D.candidate_id.to_numpy()[ids[t.r.astype(int)]];t['symbol']=D.symbol.to_numpy()[ids[t.r.astype(int)]];t['entry_date']=cal[t.entry_i.astype(int)];t['exit_date']=pd.to_datetime(np.where(t.exit_i.notna(),cal.to_numpy()[t.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));t['exit_score_at_entry']=ext[weeki[t.entry_i.astype(int)]];t['entry_during_cashcall']=t.exit_score_at_entry<2.5;t['ranking']=ranking;t['model']=name;t['period']=period;t['cost']=cost
    c=t[t.net_return.notna()];q=np.r_[1e5,cv];stop=(c.exit_code==0)&(c.net_return<0);loss=c.net_return<0
    rows.append(dict(ranking=ranking,model=name,period=period,cost=cost,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),entries=n,closed=len(c),stops=stop.sum(),stop_rate=100*stop.mean(),losses=loss.sum(),loss_rate=100*loss.mean(),win_rate=100*(c.net_return>0).mean(),big=(c.net_return>=.3).sum(),mean_return=100*c.net_return.mean(),forced=forced,forced_losses=((c.exit_code==3)&loss).sum(),exposure=100*ex.mean(),final=q[-1],cashcall_entries=t.entry_during_cashcall.sum(),profit_factor=(c.invested*c.net_return).clip(lower=0).sum()/-(c.invested*c.net_return).clip(upper=0).sum()))
    if cost==.003 and period=='full':
     eq=pd.Series(cv,index=cal[a:b]);equity.append(pd.DataFrame(dict(ranking=ranking,model=name,date=eq.index,equity=cv,exposure=ex)));trades.append(t)
     for y in range(2011,2027):
      sub=eq[eq.index.year==y];prev=eq[eq.index.year<y];p=prev.iloc[-1] if len(prev) else 1e5;v=np.r_[p,sub];ct=c[c.exit_date.dt.year==y];annual.append(dict(ranking=ranking,model=name,year=y,ret=100*(v[-1]/v[0]-1),dd=100*(v/np.maximum.accumulate(v)-1).min(),closed=len(ct),stops=((ct.exit_code==0)&(ct.net_return<0)).sum(),losses=(ct.net_return<0).sum(),forced=(ct.exit_code==3).sum(),equity=v[-1]))
     for label,(start0,end0) in slices.items():
      v=np.r_[eq[eq.index<pd.Timestamp(start0)].iloc[-1],eq.loc[start0:end0]];reg.append(dict(ranking=ranking,model=name,period=label,ret=100*(v[-1]/v[0]-1),dd=100*(v/np.maximum.accumulate(v)-1).min()))
  print(ranking,name,flush=True)
pd.DataFrame(rows).to_csv(R/'mrams_refined_52w_results.csv',index=False);pd.DataFrame(annual).to_csv(R/'mrams_refined_52w_annual.csv',index=False);pd.DataFrame(reg).to_csv(R/'mrams_refined_52w_regimes.csv',index=False);pd.concat(trades).to_csv(R/'mrams_refined_52w_trades.csv.gz',index=False);pd.concat(equity).to_csv(R/'mrams_refined_52w_equity.csv.gz',index=False)
