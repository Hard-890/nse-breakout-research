from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parent
exec((R/'mrams_52w_research.py').read_text().split('audit=(R/')[0])
from mrams_market_health import score_market
m=pd.read_csv(R/'mrams_extended_market_features_reconstructed.csv',index_col=0,parse_dates=True).reindex(idx)
sm=score_market(m);assert np.allclose(sm.partial_score,s,equal_nan=True)
valid=np.isfinite(s);cols=['points_breadth','points_trend','points_survival','points_realized_vol','points_new_highs'];P=sm[cols].to_numpy()/np.array([2,1.5,1,1,.5]);n=len(idx)
ramp=lambda x,l,h:np.clip((np.asarray(x)-l)/(h-l),0,1)
scores={'control':s.copy()}
for name,w in {'equal':[1,1,1,1,1],'breadth_heavy':[3,1.5,1,1,.5],'trend_heavy':[2,2.5,1,1,.5],'vol_heavy':[2,1.5,1,2,.5],'survival_heavy':[2,1.5,2,1,.5],'highs_heavy':[2,1.5,1,1,1.5],'no_survival':[2,1.5,0,1,.5],'no_vol':[2,1.5,1,0,.5],'no_highs':[2,1.5,1,1,0],'no_breadth':[0,1.5,1,1,.5],'no_trend':[2,0,1,1,.5]}.items():
 w=np.array(w);scores[name]=np.where(valid,P@w*10/w.sum(),np.nan)
rec=(ramp(m.delta,-.10,.10)+ramp(m.proxy.pct_change(4),-.08,.08))/2*10
dd=m.proxy/m.proxy.rolling(13,min_periods=13).max()-1
for w in [.25,.5]:
 scores[f'recovery_blend_{w}']=np.where(valid,(1-w)*s+w*rec,np.nan)
 scores[f'drawdown_blend_{w}']=np.where(valid,(1-w)*s+w*10*ramp(dd,-.15,0),np.nan)
for w in [.5,1.]:scores[f'deterioration_{w}']=np.where(valid,np.clip(s+w*np.nan_to_num(np.clip(pd.Series(s).diff(4).to_numpy(),-2,2)),0,10),np.nan)
keep=H&(D.extension30.to_numpy()<=.26);end=cal.searchsorted('2026-11-30',side='right');known=keep&D.return_40d.notna().to_numpy()&D.failure_40d.notna().to_numpy()&(di+39<end)
y=D.loc[known].groupby('signal_week').agg(n=('candidate_id','size'),fail=('failure_40d','mean'),ret=('return_40d','mean')).reindex(idx)
y['known_date']=pd.NaT
for j in np.flatnonzero(known):y.loc[idx[wi[j]],'known_date']=cal[di[j]+39]
y['market4']=m.proxy.shift(-4)/m.proxy-1
A=pd.DataFrame(P,index=idx,columns=cols);A['breadth_delta']=m.delta;A['proxy4']=m.proxy.pct_change(4);A['drawdown']=dd;A['score_delta4']=pd.Series(s,index=idx).diff(4);A=A.replace([np.inf,-np.inf],np.nan)
learn=np.full(n,np.nan);learnfail=np.full(n,np.nan);predrows=[]
for yr in range(2014,2027):
 start=pd.Timestamp(f'{yr}-01-01');tr=valid&A.notna().all(axis=1).to_numpy()&(y.n>=3).to_numpy()&(y.known_date<start).to_numpy();te=valid&A.notna().all(axis=1).to_numpy()&(idx.year==yr)
 if tr.sum()<60 or not te.any():continue
 for target,out in [('ret',learn),('fail',learnfail)]:
  est=make_pipeline(StandardScaler(),Ridge(alpha=30));est.fit(A.loc[tr],y.loc[tr,target]);p=est.predict(A.loc[te]);p0=est.predict(A.loc[tr]);sign=1 if target=='ret' else -1
  q=np.searchsorted(np.sort(sign*p0),sign*p,side='right')/len(p0);out[te]=np.quantile(s[tr],q);predrows.append(dict(year=yr,target=target,train_weeks=tr.sum(),test_weeks=te.sum(),rank_corr=pd.Series(p,index=idx[te]).corr(y.loc[te,target],method='spearman')))
for name,out in [('learn_return',learn),('learn_failure',learnfail)]:
 for w in [.25,.5,1.]:scores[f'{name}_{w}']=np.where(np.isfinite(out),(1-w)*s+w*out,s)
pd.DataFrame(predrows).to_csv(R/'mrams_score_walkforward_metrics.csv',index=False)
Dg=D.loc[known,['candidate_id','signal_week','failure_40d','return_40d']].copy();Dg['score']=s[wi[known]];Dg['band']=pd.cut(Dg.score,[-np.inf,2.5,5,6,7,8,np.inf],right=False,labels=['<2.5','2.5–5','5–6','6–7','7–8','8–10']);rows=[]
for band,g in Dg.groupby('band',observed=True):
 z=g.groupby('signal_week')[['failure_40d','return_40d']].mean();rows.append(dict(band=band,n=len(g),weeks=len(z),failure=100*g.failure_40d.mean(),return40=100*g.return_40d.mean(),week_failure=100*z.failure_40d.mean(),week_return=100*z.return_40d.mean(),market4=100*y.loc[z.index,'market4'].mean()))
pd.DataFrame(rows).to_csv(R/'mrams_score_bins.csv',index=False)
fac=[]
for name,p in zip(cols,P.T):
 for band,flag in [('weak',p<.5),('strong',p>=.5)]:
  q=known&valid[wi]&flag[wi];g=D.loc[q];z=g.groupby('signal_week')[['failure_40d','return_40d']].mean();fac.append(dict(factor=name,band=band,n=len(g),weeks=len(z),failure=100*g.failure_40d.mean(),return40=100*g.return_40d.mean(),week_failure=100*z.failure_40d.mean(),week_return=100*z.return_40d.mean()))
pd.DataFrame(fac).to_csv(R/'mrams_score_factors.csv',index=False)
src=(R/'mrams_failure_audit.py').read_text();exec(src[src.index('src=(R/'):src.index('week=cal.to_period')])
configs={name:(v,5.,2.5,np.array([.25,.5,.75,1.])) for name,v in scores.items()}
for h in [4.,4.5,5.5,6.]:configs[f'halt_{h}']=(s,h,2.5,np.array([.25,.5,.75,1.]))
for cc in [1.5,2.,3.,3.5]:configs[f'cashcall_{cc}']=(s,5.,cc,np.array([.25,.5,.75,1.]))
for name,lad in [('less_conservative',[.5,.75,1,1]),('more_conservative',[.15,.3,.5,.85]),('full_when_allowed',[1,1,1,1])]:configs[name]=(s,5.,2.5,np.array(lad))
periods={'continuous':('2011-01-01','2026-11-30'),'stress_fresh':('2024-10-01','2026-06-30'),'early_fresh':('2011-01-01','2018-12-31'),'mid_fresh':('2019-01-01','2023-12-31'),'recent_fresh':('2024-01-01','2026-11-30')}
slices={'stress':('2024-10-01','2026-06-30'),'2015-16':('2015-01-01','2016-12-31'),'2018-19':('2018-01-01','2019-12-31'),'2022':('2022-01-01','2022-12-31'),'covid_crash':('2020-01-01','2020-03-31'),'covid_recovery':('2020-04-01','2020-12-31')}
rows=[];curves=[];rk=rank-.2*(H&(D.breadth<.6)&(D.close_strength<.55))
for scope in ['H_only','all']:
 ids=np.flatnonzero(keep if scope=='H_only' else (~H|keep));ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
 for name,(score,halt,cc,lad) in configs.items():
  for pn,(ss,ee) in periods.items():
   a=cal.searchsorted(ss);b=cal.searchsorted(ee,side='right');cv,ex,ent,closed,turn,forced,logs=simlog(op,hi,lo,cl,mark,weeki,dates,score,off,wi[ids],k[ids],e[ids],av[ids],a,b,False,182,26,.10,3.,.30,halt,cc,lad,.1,.4,mi,md,.003);q=np.r_[1e5,cv];t=pd.DataFrame(logs,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);t=t[t.net_return.notna()];stop=((t.exit_code==0)&(t.net_return<0)).sum();rows.append(dict(scope=scope,model=name,period=pn,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),entries=ent,closed=len(t),stops=stop,stop_rate=100*stop/max(1,len(t)),exposure=100*ex.mean(),forced=forced,final=q[-1]))
   if pn=='continuous':
    eq=pd.Series(cv,index=cal[a:b]);curves.append(pd.DataFrame(dict(scope=scope,model=name,date=eq.index,equity=cv,exposure=ex)))
    for label,(st,en) in slices.items():
     x=np.r_[eq.loc[eq.index<pd.Timestamp(st)].iloc[-1],eq.loc[st:en]];rows.append(dict(scope=scope,model=name,period=label,ret=100*(x[-1]/x[0]-1),dd=100*(x/np.maximum.accumulate(x)-1).min()))
  print(scope,name,flush=True)
 pd.DataFrame(rows).to_csv(R/'mrams_score_backtests.csv',index=False)
pd.concat(curves).to_csv(R/'mrams_score_equity.csv.gz',index=False);pd.DataFrame(scores,index=idx).to_csv(R/'mrams_score_weekly_variants.csv');print('DONE',len(configs),len(configs)*10, 'known',known.sum(), 'weeks',valid.sum(),flush=True)
