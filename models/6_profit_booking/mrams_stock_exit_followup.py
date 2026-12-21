from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
src2=(R/'mrams_stock_exit_memory.py').read_text();exec(src2[:src2.index('# Reconstruct all completed')]); E=pd.read_csv(R/'mrams_stock_exit_episodes.csv.gz',parse_dates=['entry_date','known_date']);M=pd.read_csv(R/'mrams_stock_exit_profiles.csv.gz');fields=['q75_streak','q90_streak','q75_run_gain','q90_run_gain','q75_ema_ext','q90_ema_ext','mfe60','mean_3up_gain','mean_4up_gain','mean_next_after3','mean_next_after4','max_streak','ret3','ret4','ret5','mean_run_gain','pullback20','ema_touch20','next_down_after3','next_down_after4'];own=np.full((len(D),len(fields)),np.nan);pool=np.full_like(own,np.nan);nobs=np.zeros(len(D),int);r=M.candidate_id.to_numpy();own[r]=M[['own_'+f for f in fields]].to_numpy();pool[r]=M[['pool_'+f for f in fields]].to_numpy();nobs[r]=M.prior_episodes
# Validation: per episode, use prior completed history, compare stock vs market pooled medians on matched sample.
if not (R/'mrams_stock_exit_prediction_validation.csv.gz').exists() or not (R/'mrams_stock_exit_ema_launch.csv.gz').exists():
 A=E[fields].to_numpy();ek=E.symbol_index.to_numpy();known=E.known_i.to_numpy();obs=[]
 for day in np.unique(E.entry_i):
  ix=np.flatnonzero(known<day)
  if len(ix)<20:continue
  p=np.nanmedian(A[ix],axis=0)
  for r0 in np.flatnonzero(E.entry_i==day):
   jj=ix[ek[ix]==ek[r0]];n=len(jj)
   if n<3:continue
   st=np.nanmedian(A[jj],axis=0);st=np.where(np.isfinite(st),st,p);shr=(n*st+5*p)/(n+5)
   for j in [0,1,2,3,4,5,6,7,8,9,10,11,18,19]:
    if np.isfinite(A[r0,j]) and np.isfinite(p[j]):obs.append((r0,E.entry_date.iloc[r0].year,n,fields[j],abs(A[r0,j]-p[j]),abs(A[r0,j]-st[j]),abs(A[r0,j]-shr[j])))
 V=pd.DataFrame(obs,columns=['episode_id','year','prior_n','metric','pooled_abs_error','own_abs_error','shrunk_abs_error']);V.to_csv(R/'mrams_stock_exit_prediction_validation.csv.gz',index=False);print('VALIDATION',V.groupby('metric').agg(n=('year','size'),pool=('pooled_abs_error','mean'),own=('own_abs_error','mean'),shrunk=('shrunk_abs_error','mean')).round(5).to_string(),flush=True)
 # Moving-average launchpad: price previously pulled back from 5-session highest close >=3%,
 # current close rises and is within 1% ABOVE an increasing 10-day EMA. Compare with other qualifying pullback/up days.
 # Each episode takes at most one observation per group every five sessions; 5-day close outcome is never used for a live signal.
 launch=[]
 for r0 in E.itertuples():
  a=r0.entry_i;j=r0.symbol_index;nextok=[a+5,a+5]
  for t in range(a+5,a+55):
   if not (cl[t-1,j]/np.max(cl[t-5:t,j])-1<=-.03 and cl[t,j]>cl[t-1,j] and np.isfinite(ema[t,j])):continue
   f=int(0<=ext[t,j]<=.01 and ema[t,j]>ema[t-1,j]);
   if t<nextok[f]:continue
   nextok[f]=t+5;launch.append((r0.symbol,cal[t],cal[t+5],f,cl[t+5,j]/cl[t,j]-1))
 Q=pd.DataFrame(launch,columns=['symbol','signal_date','known_date','ema_launch','next5_return']);Q.to_csv(R/'mrams_stock_exit_ema_launch.csv.gz',index=False);print('LAUNCH',Q.groupby('ema_launch').next5_return.agg(['count','mean','median']).to_string(),flush=True)
# Reuse exact portfolio engine, adding optional market deterioration gate and max sale caps.
ss=src2[src2.index('@njit\ndef simstock'):src2.index('# Shrink stock-specific')];ss=ss.replace('maxsell,require_support):','maxsell,require_support,gate):').replace('if mode>0 and length>0','allow=(gate==0 or (w>=0 and np.isfinite(exit_score[w]) and (exit_score[w]<6 if gate==1 else (w>=4 and exit_score[w]<exit_score[w-4]-.5) if gate==2 else (w>=4 and exit_score[w]<7 and exit_score[w]<exit_score[w-4]))))\n   if allow and mode>0 and length>0');exec(ss)
exec(src2[src2.index('def th(kind)'):src2.index('\nperiods=',src2.index('def th(kind)'))]);
periods={'full':('2011-01-01','2026-11-30'),'recent':('2024-01-01','2026-11-30'),'stress':('2024-10-01','2026-06-30'),'early':('2011-01-01','2018-12-31'),'middle':('2019-01-01','2023-12-31'),'2024':('2024-01-01','2024-12-31')}
configs=[('control','fixed',0,0.,0.,0.,0.,0,0)]
for kind in ['pooled','personal','strict']:
 for mode in [2,3]:
  for gate in [0,1,2,3]:
   configs.append((f'{kind}_m{mode}_g{gate}_p30',kind,mode,.30,.05,.10,.15,3,gate))
for mode in [2,3]:
 for gate in [1,2,3]:
  for p in [.20,.30]:configs.append((f'personal_m{mode}_g{gate}_p{int(p*100)}_small','personal',mode,p,.025,.05,.075,3,gate))
configs += [('previous_best_small','personal',2,.30,.025,.05,.15,0,0),('previous_best_recent','strict',3,.20,.05,.10,.30,3,0)]
rows=[];trades=[];parts=[];eqs=[]
for nm,kind,mode,p,f1,f2,ms,supp,gate in configs:
 for pn,(st,en) in periods.items():
  for cost in ([.003,.006,.01] if pn=='full' else [.003]):
   a=cal.searchsorted(st);b=cal.searchsorted(en,side='right');cv,ex,ll,pl=simstock(op,hi,lo,cl,mark,weeki,dates,s,protect,off,wi[ids],k[ids],streak,gain,ext,TH[kind],a,b,mi,md,cost,mode,p,f1,f2,ms,supp,gate);q=np.r_[1e5,cv];t=pd.DataFrame(ll,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score','partial_fraction','total_proceeds','partial_proceeds_open','remaining_market_value']);t['candidate_id']=ids[t.r.astype(int)];t['symbol']=D.symbol.to_numpy()[t.candidate_id];t['entry_date']=cal[t.entry_i.astype(int)];t['exit_date']=pd.to_datetime(np.where(t.exit_i.notna(),cal.to_numpy()[t.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));t['model']=nm;t['period']=pn;t['prior_episodes']=nobs[t.candidate_id];c=t[t.net_return.notna()]
   rec=dict(model=nm,kind=kind,mode=mode,gate=gate,minprofit=p,cost=cost,period=pn,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),final=q[-1],entries=len(t),closed=len(c),win_rate=100*(c.net_return>0).mean(),stop_rate=100*((c.exit_code==0)&(c.net_return<0)).mean(),big=(c.net_return>=.30).sum(),mean_return=100*c.net_return.mean(),partial_orders=len(pl),partial_positions=(t.partial_fraction>0).sum(),exposure=100*ex.mean());rows.append(rec)
   if pn in ['full','recent','stress'] and cost==.003:
    trades.append(t);eqs.append(pd.DataFrame(dict(model=nm,period=pn,date=cal[a:b],equity=cv,exposure=ex)));pp=pd.DataFrame(pl,columns=['r','entry_i','sale_i','sale_price','fraction','gross_gain','net_proceeds']);pp['candidate_id']=ids[pp.r.astype(int)];pp['symbol']=D.symbol.to_numpy()[pp.candidate_id];pp['entry_date']=cal[pp.entry_i.astype(int)];pp['sale_date']=cal[pp.sale_i.astype(int)];pp['model']=nm;pp['period']=pn;parts.append(pp)
 print(nm,[(r['period'],round(r['cagr'],3),round(r['ret'],2),r['partial_orders']) for r in rows[-8:] if r['cost']==.003],flush=True);pd.DataFrame(rows).to_csv(R/'mrams_stock_exit_followup_backtests.csv',index=False)
pd.concat(trades).to_csv(R/'mrams_stock_exit_followup_trades.csv.gz',index=False);pd.concat(parts).to_csv(R/'mrams_stock_exit_followup_sales.csv.gz',index=False);pd.concat(eqs).to_csv(R/'mrams_stock_exit_followup_equity.csv.gz',index=False);print('DONE',len(rows),flush=True)
