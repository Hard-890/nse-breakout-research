from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
exec((R/'mrams_refined_52w_replay.py').read_text().split('configs=')[0])
Z=pd.read_csv(R/'mrams_52w_sequence_candidates.csv.gz').set_index('candidate_id'); flag=Z.near_pivot_4of8.reindex(D.candidate_id,fill_value=False).to_numpy(bool)
rk=r1+.025*flag; ids=np.flatnonzero(keep); ids=ids[np.lexsort((ids,-rk[ids],di[ids]))]; off=np.searchsorted(di[ids],np.arange(len(cal)+1))
end=cal.searchsorted('2026-11-30',side='right'); begin=cal.searchsorted('2011-01-01')
# Stock-specific daily movement series, including the pre-entry history.
ema=pd.DataFrame(cl).ewm(span=10,adjust=False,min_periods=10,ignore_na=True).mean().to_numpy(); ext=cl/ema-1
@njit
def daily_runs(cl):
 n,m=cl.shape; streak=np.zeros((n,m),np.int16); gain=np.zeros((n,m));
 for i in range(1,n):
  for j in range(m):
   if np.isfinite(cl[i,j]) and np.isfinite(cl[i-1,j]) and cl[i,j]>cl[i-1,j]:
    streak[i,j]=streak[i-1,j]+1;gain[i,j]=(1+gain[i-1,j])*cl[i,j]/cl[i-1,j]-1
 return streak,gain
streak,gain=daily_runs(cl)
# Reconstruct all completed weekly 52-week high close signals in archived candidate-symbol universe,
# not just the trades or original technical-filtered breakout signals.
wh=pd.DataFrame(hi,index=cal).resample('W-FRI').max().reindex(idx); piv=wh.shift(1).rolling(52,min_periods=52).max(); signals=np.argwhere((C>piv).to_numpy())
last=np.full(len(syms),-10000); episodes=[]; runs=[]
for w,j in signals:
 a=cal.searchsorted(idx[w],side='right');b=a+60
 if a<begin or b>end or a-last[j]<60 or not np.isfinite(op[a,j]) or not np.isfinite(cl[a:b,j]).all():continue
 p=op[a,j];z=cl[a:b,j];ss=streak[a:b,j];gg=gain[a:b,j];ee=ext[a:b,j];last[j]=a
 # completed up runs: ignore any run started before entry, or not resolved within the window
 rr=np.flatnonzero((ss[:-1]>0)&(ss[1:]==0)); rr=rr[rr+1>=ss[rr]]
 lengths=ss[rr]; gl=gg[rr]; xx=ee[rr]; nextret=z[rr+1]/z[rr]-1
 if len(rr)<3:continue
 seq3=np.flatnonzero((ss==3)&(np.arange(60)>=2)&(np.arange(60)<59)); seq4=np.flatnonzero((ss==4)&(np.arange(60)>=3)&(np.arange(60)<59))
 def m(x):return np.mean(x) if len(x) else np.nan
 def q(x,v):return np.quantile(x,v) if len(x) else np.nan
 eid=len(episodes)
 episodes.append(dict(episode_id=eid,symbol=syms[j],symbol_index=j,entry_i=a,known_i=b-1,entry_date=cal[a],known_date=cal[b-1],ret3=z[2]/p-1,ret4=z[3]/p-1,ret5=z[4]/p-1,mfe20=np.max(hi[a:a+20,j])/p-1,mfe60=np.max(hi[a:b,j])/p-1,mae60=np.min(lo[a:b,j])/p-1,run_count=len(rr),max_streak=lengths.max(),mean_streak=m(lengths),q75_streak=q(lengths,.75),q90_streak=q(lengths,.9),mean_run_gain=m(gl),q75_run_gain=q(gl,.75),q90_run_gain=q(gl,.9),q75_ema_ext=q(ee[ss>0],.75),q90_ema_ext=q(ee[ss>0],.9),mean_3up_gain=m(gg[seq3]),mean_4up_gain=m(gg[seq4]),mean_next_after3=m(z[seq3+1]/z[seq3]-1),mean_next_after4=m(z[seq4+1]/z[seq4]-1),next_down_after3=m((z[seq3+1]<z[seq3]).astype(float)),next_down_after4=m((z[seq4+1]<z[seq4]).astype(float)),pullback20=np.min(z[:20]/np.maximum.accumulate(z[:20])-1),ema_touch20=np.mean(z[:20]<=ema[a:a+20,j])))
 for n,l,g,x,nr in zip(rr,lengths,gl,xx,nextret):runs.append(dict(episode_id=eid,symbol=syms[j],end_date=cal[a+n],length=l,gain=g,ema_ext=x,next_return=nr,known_date=cal[b-1]))
E=pd.DataFrame(episodes);E.to_csv(R/'mrams_stock_exit_episodes.csv.gz',index=False);pd.DataFrame(runs).to_csv(R/'mrams_stock_exit_rallies.csv.gz',index=False)
print('episodes',len(E),'symbols',E.symbol.nunique(),'runs',len(runs),flush=True)
# Freeze prior-only memory at each actual candidate entry. All outcomes must be completed before entry.
fields=['q75_streak','q90_streak','q75_run_gain','q90_run_gain','q75_ema_ext','q90_ema_ext','mfe60','mean_3up_gain','mean_4up_gain','mean_next_after3','mean_next_after4','max_streak','ret3','ret4','ret5','mean_run_gain','pullback20','ema_touch20','next_down_after3','next_down_after4']
A=E[fields].to_numpy(); ek=E.symbol_index.to_numpy(); known=E.known_i.to_numpy(); N=len(D);own=np.full((N,len(fields)),np.nan);pool=np.full_like(own,np.nan);nobs=np.zeros(N,int);profiles=[]
for a in np.unique(di[ids]):
 ix=np.flatnonzero(known<a); rr=ids[di[ids]==a];
 if len(ix)<20:continue
 globalv=np.nanmedian(A[ix],axis=0)
 for r in rr:
  jj=ix[ek[ix]==k[r]];nobs[r]=len(jj);pool[r]=globalv
  if len(jj):own[r]=np.nanmedian(A[jj],axis=0)
  profiles.append(dict(candidate_id=r,symbol=D.symbol.iloc[r],entry_date=cal[a],prior_episodes=len(jj),prior_max_streak_observed=E.max_streak.iloc[jj].max() if len(jj) else np.nan,**{f'own_{f}':own[r,t] for t,f in enumerate(fields)},**{f'pool_{f}':globalv[t] for t,f in enumerate(fields)}))
M=pd.DataFrame(profiles);M.to_csv(R/'mrams_stock_exit_profiles.csv.gz',index=False); print('profiles',len(M),'support>=3',int((M.prior_episodes>=3).sum()),'support>=5',int((M.prior_episodes>=5).sum()),flush=True)
# Fixed ranking & entry/exit control unchanged. Partial sells at next open, using previous close only.
# Costs proportional to sold original notional. All realised partial P&L included in completed trade return.
# Uses original cooldown, full exits, 10% stop, 182 days. Repeated rally bookings reset after a non-up day.
@njit
def simstock(op,hi,lo,cl,mark,weeki,dates,score,exit_score,offset,wi0,k0,streak,gain,ext,threshold,a,b,mi,md,cost,mode,minprofit,f1,f2,maxsell,require_support):
 n=op.shape[1];qty=np.zeros(n);amt=np.zeros(n);ent=np.zeros(n);stop=np.zeros(n);entry0=np.zeros(n,np.int64);last=np.full(n,-999,np.int64);active=np.empty(n,np.int64);na=0;cash=1e5;pending=np.zeros(n,np.bool_);remain=np.ones(n);realized=np.zeros(n);book=np.zeros(n);stage=np.zeros(n,np.int64);row=np.zeros(n,np.int64);enid=np.zeros(n,np.int64);curve=np.empty(b-a);expos=np.empty(b-a);logs=np.full((len(k0),13),np.nan);part=np.empty(((b-a)*10,7));np0=0;entries=0
 for i in range(a,b):
  w=weeki[i];s=score[w] if w>=0 else np.nan;cc=w>=0 and np.isfinite(exit_score[w]) and exit_score[w]<2.5;cap=0.
  if np.isfinite(s) and s>=5:cap=.25 if s<6 else .5 if s<7 else .75 if s<8 else 1.
  j=0
  while j<na:
   k=active[j];o=op[i,k]
   if cc or (k==mi and dates[i]>=md):pending[k]=True
   reason=3 if pending[k] else 2 if dates[i]>=dates[entry0[k]]+182 else 0 if o<=stop[k] else -1
   if np.isfinite(o) and reason>=0:
    v=qty[k]*o-cost*amt[k]*remain[k];cash+=v;realized[k]+=v;logs[enid[k],4]=i;logs[enid[k],5]=o;logs[enid[k],6]=reason;logs[enid[k],7]=realized[k]/amt[k]-1;logs[enid[k],9]=1-remain[k];logs[enid[k],10]=realized[k];qty[k]=0;na-=1;active[j]=active[na];continue
   if np.isfinite(o) and book[k]>0:
    f=min(book[k],remain[k]);v=amt[k]*f/ent[k]*o-cost*amt[k]*f;cash+=v;realized[k]+=v;qty[k]-=amt[k]*f/ent[k];remain[k]-=f;part[np0,0]=row[k];part[np0,1]=entry0[k];part[np0,2]=i;part[np0,3]=o;part[np0,4]=f;part[np0,5]=o/ent[k]-1;part[np0,6]=v;np0+=1;book[k]=0
   j+=1
  exposure=0.
  for j in range(na):
   k=active[j];p=op[i,k] if np.isfinite(op[i,k]) else mark[i-1,k] if i else np.nan
   if not np.isfinite(p):p=ent[k]
   exposure+=qty[k]*p
  eq=cash+exposure
  for r in range(offset[i],offset[i+1]):
   k=k0[r];o=op[i,k]
   if wi0[r]<weeki[a]+1 or cap<=0 or (k==mi and dates[i]>=md) or qty[k]>0 or na>=10 or wi0[r]-last[k]<26 or not np.isfinite(o):continue
   v=min(eq*.1,cash/(1+cost),max(0,cap*eq-exposure))
   if v<1000:continue
   cash-=v;exposure+=v;logs[entries,0]=r;logs[entries,1]=i;logs[entries,2]=o;logs[entries,3]=v;logs[entries,8]=s;enid[k]=entries;entries+=1;last[k]=wi0[r];qty[k]=v/o;amt[k]=v;ent[k]=o;stop[k]=max(.01*o,o*(1-.10));entry0[k]=i;pending[k]=False;active[na]=k;na+=1;remain[k]=1.;realized[k]=0.;book[k]=0.;stage[k]=0;row[k]=r
  j=0
  while j<na:
   k=active[j];o=op[i,k];l=lo[i,k];c=cl[i,k]
   if not np.isfinite(c):j+=1;continue
   if l<=stop[k]:
    p=min(o,stop[k]);v=qty[k]*p-cost*amt[k]*remain[k];cash+=v;realized[k]+=v;logs[enid[k],4]=i;logs[enid[k],5]=p;logs[enid[k],6]=0;logs[enid[k],7]=realized[k]/amt[k]-1;logs[enid[k],9]=1-remain[k];logs[enid[k],10]=realized[k];qty[k]=0;na-=1;active[j]=active[na];continue
   r=row[k];length=streak[i,k];g=gain[i,k];x=ext[i,k];profit=c/ent[k]-1
   if length==0:stage[k]=0
   if mode>0 and length>0 and profit>=minprofit and (1-remain[k])<maxsell-1e-9 and threshold[r,7]>=require_support and book[k]==0.:
    # thresholds: len1,len2,gain1,gain2,ema1,ema2,60d max gain,n
    t=threshold[r];first=False;second=False
    if mode==1:first=length>=t[0];second=length>=t[1]
    elif mode==2:first=length>=t[0] and (g>=t[2] or x>=t[4]);second=length>=t[1] and (g>=t[3] or x>=t[5])
    elif mode==3:first=(g>=t[2] and x>=t[4]);second=(g>=t[3] and x>=t[5])
    elif mode==4:first=(profit>=t[6] and length>=t[0]);second=(profit>=1.3*t[6] and length>=t[1])
    if second and stage[k]<2:
     book[k]=min(f2+(f1 if stage[k]==0 else 0.),maxsell-(1-remain[k]));stage[k]=2
    elif first and stage[k]==0:
     book[k]=min(f1,maxsell-(1-remain[k]));stage[k]=1
   j+=1
  val=0.
  for j in range(na):
   k=active[j];val+=qty[k]*mark[i,k];logs[enid[k],9]=1-remain[k];logs[enid[k],11]=realized[k];logs[enid[k],12]=qty[k]*mark[i,k]
  eq=cash+val;curve[i-a]=eq;expos[i-a]=val/eq
 return curve,expos,logs[:entries],part[:np0]
# Shrink stock-specific history towards the pooled profile, which also evolves in time.
# Conservative quantiles, avoid arbitrary extreme estimates from a small sample.
def th(kind):
 w=nobs/(nobs+5);w=np.where(nobs>=3,w,0.);v=np.where(np.isfinite(own),own,pool)
 A=pool if kind=='pooled' else w[:,None]*v+(1-w[:,None])*pool
 if kind=='strict':A=np.where((nobs>=3)[:,None],v,pool)
 T=np.column_stack([np.clip(np.ceil(A[:,0]),2,5),np.clip(np.ceil(A[:,1]),3,7),np.clip(A[:,2],.02,.30),np.clip(A[:,3],.04,.50),np.clip(A[:,4],.02,.25),np.clip(A[:,5],.03,.40),np.clip(A[:,6],.08,1.0),nobs]);T[:,1]=np.maximum(T[:,1],T[:,0]+1)
 if kind=='fixed':T[:,0]=3;T[:,1]=4;T[:,2]=.05;T[:,3]=.08;T[:,4]=.05;T[:,5]=.08;T[:,6]=.30
 return T[ids]
TH={n:th(n) for n in ['fixed','pooled','personal','strict']}
periods={'full':('2011-01-01','2026-11-30'),'recent':('2024-01-01','2026-11-30'),'stress':('2024-10-01','2026-06-30'),'early':('2011-01-01','2018-12-31'),'middle':('2019-01-01','2023-12-31'),'2024':('2024-01-01','2024-12-31')}
configs=[('control','fixed',0,0.,0.,0.,0.,0)]
for kind in TH:
 for mode in [1,2,3,4]:
  for minprofit in [.10,.20,.30]:
   configs.append((f'{kind}_m{mode}_p{int(minprofit*100)}',kind,mode,minprofit,.05,.10,.30,3 if kind=='strict' else 0))
for p in [.10,.20,.30]:
 for f in [.5,1.5]:configs.append((f'personal_m2_p{int(p*100)}_size{f}','personal',2,p,.05*f,.10*f,.30*f,0))
rows=[];trade=[];parts=[];eqs=[]
for name,kind,mode,mp,f1,f2,ms,support in configs:
 for pn,(start,finish) in periods.items():
  a=cal.searchsorted(start);b=cal.searchsorted(finish,side='right');cv,ex,ll,pl=simstock(op,hi,lo,cl,mark,weeki,dates,s,protect,off,wi[ids],k[ids],streak,gain,ext,TH[kind],a,b,mi,md,.003,mode,mp,f1,f2,ms,support)
  q=np.r_[1e5,cv];t=pd.DataFrame(ll,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score','partial_fraction','total_proceeds','partial_proceeds_open','remaining_market_value']);t['candidate_id']=ids[t.r.astype(int)];t['symbol']=D.symbol.to_numpy()[t.candidate_id];t['entry_date']=cal[t.entry_i.astype(int)];t['exit_date']=pd.to_datetime(np.where(t.exit_i.notna(),cal.to_numpy()[t.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));t['model']=name;t['period']=pn;t['prior_episodes']=nobs[t.candidate_id];c=t[t.net_return.notna()]
  rec=dict(model=name,kind=kind,mode=mode,minprofit=mp,period=pn,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),final=q[-1],entries=len(t),closed=len(c),wins=(c.net_return>0).sum(),losses=(c.net_return<0).sum(),stops=((c.exit_code==0)&(c.net_return<0)).sum(),win_rate=100*(c.net_return>0).mean(),stop_rate=100*((c.exit_code==0)&(c.net_return<0)).mean(),big=(c.net_return>=.30).sum(),mean_return=100*c.net_return.mean(),partial_orders=len(pl),partial_positions=(t.partial_fraction>0).sum(),mean_partial_fraction=t.partial_fraction.mean(),exposure=100*ex.mean());rows.append(rec)
  if name=='control' and pn=='full':assert abs(rec['cagr']-18.384814581935018)<1e-8,rec
  if pn in ['full','recent','stress']:
   trade.append(t);eqs.append(pd.DataFrame(dict(model=name,period=pn,date=cal[a:b],equity=cv,exposure=ex)));pp=pd.DataFrame(pl,columns=['r','entry_i','sale_i','sale_price','fraction','gross_gain','net_proceeds']);pp['candidate_id']=ids[pp.r.astype(int)];pp['symbol']=D.symbol.to_numpy()[pp.candidate_id];pp['entry_date']=cal[pp.entry_i.astype(int)];pp['sale_date']=cal[pp.sale_i.astype(int)];pp['model']=name;pp['period']=pn;parts.append(pp)
 print(name,[(r['period'],round(r['cagr'],3),round(r['ret'],2),r['partial_orders']) for r in rows[-len(periods):]],flush=True)
 pd.DataFrame(rows).to_csv(R/'mrams_stock_exit_backtests.csv',index=False)
pd.concat(trade).to_csv(R/'mrams_stock_exit_trades.csv.gz',index=False);pd.concat(parts).to_csv(R/'mrams_stock_exit_sales.csv.gz',index=False);pd.concat(eqs).to_csv(R/'mrams_stock_exit_equity.csv.gz',index=False)
print('COMPLETE',len(rows),flush=True)
