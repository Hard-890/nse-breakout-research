from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
src0=(R/'mrams_refined_52w_replay.py').read_text();exec(src0[:src0.index('configs=')]);print('control reconstructed',flush=True)
# All archived H candidates including originally blocked events. Features use only signal week and earlier.
W=pd.DataFrame(hi,index=cal).resample('W-FRI').max().reindex(idx).to_numpy();Lw=pd.DataFrame(lo,index=cal).resample('W-FRI').min().reindex(idx).to_numpy();Cw=C.to_numpy();Ow=pd.DataFrame(op,index=cal).resample('W-FRI').first().reindex(idx).to_numpy();p=D.pivot_adjusted.to_numpy();a=cal.searchsorted('2011-01-01');b=cal.searchsorted('2026-11-30',side='right')
# Recompute outcomes under latest protection meter; no entry after original gate or while protection cashcall active.
@njit
def outcomes():
 n=len(k);r=np.full(n,np.nan);kn=np.full(n,-1);st=np.full(n,np.nan);mfe=np.full(n,np.nan)
 for j in range(n):
  i=di[j];u=k[j]
  if not H[j] or i<a or i>=b or not np.isfinite(s[wi[j]]) or s[wi[j]]<5 or not np.isfinite(op[i,u]) or (np.isfinite(protect[weeki[i]]) and protect[weeki[i]]<2.5):continue
  price=op[i,u];pending=False;mx=price
  for t in range(i,b):
   o=op[t,u];pending=pending or (np.isfinite(protect[weeki[t]]) and protect[weeki[t]]<2.5)
   if not np.isfinite(o):continue
   v=np.nan;stop=False
   if (u==mi and dates[t]>=md) or pending or dates[t]-dates[i]>=182:v=o
   elif o<=price*.9:v=o;stop=True
   elif lo[t,u]<=price*.9:v=price*.9;stop=True
   if np.isfinite(v):r[j]=v/price-1-.003;kn[j]=t;st[j]=1. if stop else 0.;mfe[j]=mx/price-1;break
   if np.isfinite(hi[t,u]):mx=max(mx,hi[t,u])
 return r,kn,st,mfe
rr,kk,ss,mm=outcomes();train=L.training_sample.to_numpy(bool)&keep&np.isfinite(rr);eligible=keep&np.isfinite(s[wi])&(s[wi]>=5)&(di<b)
print('labels',H.sum(),keep.sum(),train.sum(),flush=True)
# Use contiguous weekly windows, no filling missing bars.
def lag(mat,j):return mat[np.maximum(wi-j,0),k]*np.where(wi>=j,1,np.nan)
def depth(start,end):
 h=np.column_stack([lag(W,j) for j in range(start,end+1)]);l=np.column_stack([lag(Lw,j) for j in range(start,end+1)]);return 1-l.min(1)/h.max(1)
def seq(mat,start,end):return np.column_stack([lag(mat,j) for j in range(end,start-1,-1)])
d1=depth(1,4);d2=depth(5,8);d3=depth(9,12);d4=depth(13,16)
cs=seq(Cw,1,13);ls=seq(Lw,1,12);hs=seq(W,1,12);prev=seq(Cw,2,13);cur=seq(Cw,1,12);piv=p[:,None];ranges=seq(W,1,12)-seq(Lw,1,12);trs=np.maximum(ranges,np.maximum(abs(seq(W,1,12)-prev),abs(seq(Lw,1,12)-prev)))/prev
# Actual pivot age and prior tests, exclude signal week.
prior52=seq(W,1,52);age=52-np.argmax(np.where(np.isfinite(prior52),prior52,-np.inf),axis=1);age=np.where(np.isfinite(prior52).all(1),age,np.nan)
market=pd.read_csv(R/'mrams_extended_market_features_reconstructed.csv',index_col=0,parse_dates=True).reindex(idx).proxy.to_numpy();rs=Cw/market[:,None];rs4=lag(rs,0)/lag(rs,4)-1;rs_prev=lag(rs,4)/lag(rs,13)-1
up=(cur>prev);recent=cs[:,-5:];older=cs[:,-9:-4]
F=pd.DataFrame(dict(depth_recent=d1,depth_middle=d2,depth_old=d3,depth_older=d4,depth_ratio=d1/np.maximum(d2,.005),three_step=(d1<d2)&(d2<d3),higher_lows=(np.diff(ls[:,-5:],axis=1)>0).sum(1),low_rise=ls[:,-4:].min(1)/ls[:,-8:-4].min(1)-1,pivot_age=age,pivot_tests=((hs>=piv*.97)&(hs<=piv*1.001)).sum(1),near_pivot_closes=(cs[:,-8:]>=piv*.95).sum(1),prior_close_dist=lag(Cw,1)/p-1,breakout_gain=lag(Cw,0)/lag(Cw,1)-1,up_weeks=up.sum(1),range_ratio=trs[:,-4:].mean(1)/np.maximum(trs[:,:4].mean(1),.001),rs4=rs4,rs_acceleration=rs4/4-rs_prev/9,prior_return4=lag(Cw,1)/lag(Cw,5)-1,prior_return8=lag(Cw,1)/lag(Cw,9)-1,prior_return12=lag(Cw,1)/lag(Cw,13)-1,close_strength=D.close_strength,upper_wick=D.upper_wick,extension=D.extension30,atr=D.atr_pct,breakout_extension=D.pivot_extension))
# Require complete 13 weeks for sequence tests; no missing-bar classifications.
valid=np.isfinite(cs).all(1)&np.isfinite(ls).all(1)&np.isfinite(hs).all(1)&np.isfinite(p)
flags={'progressive_3block_contraction':(d1<d2)&(d2<d3),'tight_after_deep':(D.depth12>.25)&(d1<=.10),'recent_range_half_middle':d1<=.5*d2,'higher_lows_3of4':F.higher_lows>=3,'rising_base_floor':F.low_rise>=.03,'repeated_pivot_tests':F.pivot_tests>=3,'near_pivot_4of8':F.near_pivot_closes>=4,'fresh_pivot_13w':age>=13,'very_fresh_pivot_26w':age>=26,'prior_close_near_pivot':F.prior_close_dist>=-.03,'quiet_4w_before':abs(F.prior_return4)<=.05,'strong_breakout_after_quiet':(abs(F.prior_return4)<=.05)&(F.breakout_gain>=.03),'rs_turn':(rs_prev<=0)&(rs4>0),'rs_acceleration':F.rs_acceleration>0,'contract_and_strong':(F.range_ratio<=.8)&(D.close_strength>=.75),'rising_floor_and_contract':(F.low_rise>=.03)&(d1<d2)}
# Verify original ranking and run independently learned, lagged models.
flags={n:np.asarray(v)&valid for n,v in flags.items()};F=F.replace([np.inf,-np.inf],np.nan);train&=valid
stats=[]
for n,flag in flags.items():
 for period,mask in [('all',train),('2011-18',train&(D.year<=2018)),('2019-23',train&(D.year>=2019)&(D.year<=2023)),('2024-26',train&(D.year>=2024))]+[(str(y),train&(D.year==y)) for y in range(2011,2027)]:
  g=mask&flag;o=mask&~flag
  if min(g.sum(),o.sum())<5:continue
  stats.append(dict(pattern=n,period=period,n=g.sum(),other_n=o.sum(),win=100*(rr[g]>0).mean(),other_win=100*(rr[o]>0).mean(),big=100*(rr[g]>=.3).mean(),other_big=100*(rr[o]>=.3).mean(),stop=100*ss[g].mean(),other_stop=100*ss[o].mean(),mean=100*rr[g].mean(),other_mean=100*rr[o].mean()))
S=pd.DataFrame(stats);S.to_csv(R/'mrams_52w_sequence_patterns.csv',index=False);print(S[S.period=='all'].round(2).to_string(index=False),flush=True)
# Daily context learning: smoothed contrasts, resolved strictly before entry, all flags fixed.
flagsarr=np.column_stack(list(flags.values()));reward=np.clip(rr,-.3,1.5);win=(rr>0).astype(float);big=(rr>=.3).astype(float);risk=ss;reg=(s[wi]>=7).astype(int)*2+(D.delta.to_numpy()>0).astype(int);B=np.zeros((len(D),8));P2=np.zeros((len(D),3));metrics=[]
for day in np.unique(di[eligible]):
 ids=np.flatnonzero(train&(kk<day));today=np.flatnonzero(eligible&(di==day)&valid)
 for r in today:
  for off,sub in [(0,ids),(4,ids[reg[ids]==reg[r]])]:
   if len(sub)<100:continue
   f=flagsarr[sub]==flagsarr[r];ng=f.sum(0);no=len(sub)-ng;ok=(ng>=20)&(no>=20)
   if not ok.any():continue
   for j,y in enumerate([reward,win,big,risk]):
    z=y[sub];m=z.mean();eff=((f.T@z+20*m)/(ng+20)-((~f).T@z+20*m)/(no+20))*np.minimum(1,np.minimum(ng,no)/50);B[r,off+j]=eff[ok].mean()
for y in range(2011,2027):
 start=cal.searchsorted(f'{y}-01-01');end=cal.searchsorted(f'{y+1}-01-01');tr=train&(kk<start);te=eligible&valid&(di>=start)&(di<end)
 if tr.sum()<100 or not te.any():continue
 for j,(target,est) in enumerate([(reward,Ridge(alpha=50)),(win,LogisticRegression(C=.1,max_iter=500)),(big,LogisticRegression(C=.1,max_iter=500))]):
  model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est);model.fit(F.loc[tr],target[tr]);pr=model.predict(F.loc[te]) if j==0 else model.predict_proba(F.loc[te])[:,1];P2[te,j]=pr-target[tr].mean();ii=np.flatnonzero(te);m=np.isfinite(rr[ii]);obs=ii[m];v=pr[m];metrics.append(dict(year=y,target=j,train=tr.sum(),test=m.sum(),spearman=pd.Series(v).corr(pd.Series(rr[obs]),method='spearman'),auc=roc_auc_score(target[obs],v) if j and len(np.unique(target[obs]))==2 else np.nan))
pd.DataFrame(metrics).to_csv(R/'mrams_52w_sequence_walkforward.csv',index=False)
# Small, explicit rank perturbations. No exit changes.
models={'control':(np.zeros(len(D)),keep),'fixed_control':(r0-r1,keep)}
for j,name in enumerate(['global_return','global_win','global_big','global_stop','context_return','context_win','context_big','context_stop']):
 for wgt in [1.,2.]:models[f'{name}_{wgt}']=(np.clip(B[:,j]*wgt*(-1 if j%4==3 else 1),-.15,.15),keep)
for j,n in enumerate(['ridge_return','logistic_win','logistic_big']):
 for wgt in [.5,1.]:models[f'{n}_{wgt}']=(np.clip(P2[:,j]*wgt,-.15,.15),keep)
# Technical hypotheses (retrospective sensitivity, not untouched tests).
for n in ['progressive_3block_contraction','repeated_pivot_tests','fresh_pivot_13w','prior_close_near_pivot','rs_turn','rising_floor_and_contract','strong_breakout_after_quiet']:
 for wgt in [.05,.10]:models[f'bonus_{n}_{wgt}']=(wgt*flags[n],keep)
models['first_break_only']=(np.zeros(len(D)),keep&(X.prior4_high52<1));models['context_joint']=(np.clip(B[:,4]+.5*B[:,5]-.5*B[:,7],-.15,.15),keep)
periods={'full':('2011-01-01','2026-11-30'),'fresh_stress':('2024-10-01','2026-06-30'),'fresh_early':('2011-01-01','2018-12-31'),'fresh_middle':('2019-01-01','2023-12-31'),'fresh_recent':('2024-01-01','2026-11-30')};results=[];equities=[];trades=[]
for name,(bonus,mask) in models.items():
 rk=r1+bonus;ids=np.flatnonzero(mask);ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
 for pn,(start,end) in periods.items():
  aa=cal.searchsorted(start);bb=cal.searchsorted(end,side='right')
  for cost in ([.003,.006] if pn=='full' else [.003]):
   cv,ex,n,closed,turn,forced,logs=simsplit(op,hi,lo,cl,mark,weeki,dates,s,protect,off,wi[ids],k[ids],e[ids],av[ids],aa,bb,False,182,26,.10,3.,.30,5.,2.5,lad,.1,.4,mi,md,cost);q=np.r_[1e5,cv];t=pd.DataFrame(logs,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);t['candidate_id']=D.candidate_id.to_numpy()[ids[t.r.astype(int)]];c=t[t.net_return.notna()];stop=(c.exit_code==0)&(c.net_return<0);loss=c.net_return<0;results.append(dict(model=name,period=pn,cost=cost,cagr=100*((q[-1]/q[0])**(365.25/(dates[bb-1]-dates[aa]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),closed=len(c),stops=stop.sum(),stop_rate=100*stop.mean(),loss_rate=100*loss.mean(),win=100*(c.net_return>0).mean(),big=(c.net_return>=.3).sum(),mean=100*c.net_return.mean(),forced=forced,final=q[-1]))
   if pn=='full' and cost==.003:
    eq=pd.Series(cv,index=cal[aa:bb]);equities.append(pd.DataFrame(dict(model=name,date=eq.index,equity=cv)));t['model']=name;t['symbol']=D.symbol.to_numpy()[ids[t.r.astype(int)]];t['entry_date']=cal[t.entry_i.astype(int)];t['exit_date']=pd.to_datetime(np.where(t.exit_i.notna(),cal.to_numpy()[t.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));trades.append(t)
    for pn0,(st0,en0) in {'stress':('2024-10-01','2026-06-30'),'2022':('2022-01-01','2022-12-31'),'covid_crash':('2020-01-01','2020-03-31'),'covid_recovery':('2020-04-01','2020-12-31'),'2015-16':('2015-01-01','2016-12-31'),'2018-19':('2018-01-01','2019-12-31')}.items():
     v=np.r_[eq[eq.index<pd.Timestamp(st0)].iloc[-1],eq.loc[st0:en0]];results.append(dict(model=name,period=pn0,cost=cost,ret=100*(v[-1]/v[0]-1),dd=100*(v/np.maximum.accumulate(v)-1).min()))
 pd.DataFrame(results).to_csv(R/'mrams_52w_sequence_backtests.csv',index=False)
print('RESULTS',pd.DataFrame(results).query('period=="full" and cost==0.003').sort_values('cagr',ascending=False).round(3).to_string(index=False),flush=True)
Z=pd.concat([D[['candidate_id','symbol','signal_week','entry_session','score','extension30','engine']],F,pd.DataFrame(flags)],axis=1);Z['shadow_return']=rr;Z['stop']=ss;Z['known_date']=pd.to_datetime(np.where(kk>=0,cal.to_numpy()[kk.clip(min=0)],np.datetime64('NaT')));Z['training']=train;Z['eligible']=eligible;Z['valid_sequence']=valid
Z[H].to_csv(R/'mrams_52w_sequence_candidates.csv.gz',index=False);pd.concat(equities).to_csv(R/'mrams_52w_sequence_equity.csv.gz',index=False);pd.concat(trades).to_csv(R/'mrams_52w_sequence_trades.csv.gz',index=False)
