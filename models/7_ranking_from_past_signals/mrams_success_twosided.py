from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
exec((R/'mrams_52w_research.py').read_text().split('audit=(R/')[0])
L=pd.read_csv(R/'mrams_chronological_candidates.csv.gz');assert np.array_equal(L.candidate_id,D.candidate_id)
a=cal.searchsorted('2011-01-01');b=cal.searchsorted('2026-11-30',side='right')
@njit
def shadows(op,hi,lo,di,k,H,wi,s,weeki,dates,a,b,mi,md):
 n=len(k);ret=np.full(n,np.nan);known=np.full(n,-1);stop=np.full(n,np.nan)
 for r in range(n):
  i=di[r];j=k[r]
  if not H[r] or i<a or i>=b or not np.isfinite(s[wi[r]]) or s[wi[r]]<5 or not np.isfinite(op[i,j]):continue
  p=op[i,j];pending=False
  for t in range(i,b):
   o=op[t,j];pending=pending or (np.isfinite(s[weeki[t]]) and s[weeki[t]]<2.5)
   if not np.isfinite(o):continue
   v=np.nan;loss=False
   if (j==mi and dates[t]>=md) or pending or dates[t]-dates[i]>=182:v=o
   elif o<=p*.9:v=o;loss=True
   elif lo[t,j]<=p*.9:v=p*.9;loss=True
   if np.isfinite(v):ret[r]=v/p-1-.003;known[r]=t;stop[r]=1. if loss else 0.;break
 return ret,known,stop
ret,known,st=shadows(op,hi,lo,di,k,H,wi,s,weeki,dates,a,b,mi,md)
train=L.training_sample.to_numpy(bool)&np.isfinite(ret);eligible=H&(D.extension30.to_numpy()<=.26)&np.isfinite(s[wi])&(s[wi]>=5)&(di<b)
flags={'extension_le20':D.extension30<=.20,'atr_le7':D.atr_pct<=.07,'depth12_le25':D.depth12<=.25,'depth4_le10':D.depth4<=.10,'contraction_le085':D.contraction<=.85,'strong_close':D.close_strength>=.75,'pivot_le3':D.pivot_extension<=.03,'repeat_high':X.prior4_high52>=1,'rs13_positive':D.rs13>0,'moderate_ret4':D.ret4<=.10,'low_ext_low_atr':(D.extension30<=.20)&(D.atr_pct<=.07),'tight_contracted':(D.depth4<=.10)&(D.contraction<=.85)}
F=np.column_stack(list(flags.values()));Y=(ret>0).astype(float);B=(ret>=.30).astype(float);T=np.clip(ret,-.30,1.5);reg=np.where(s[wi]<7,0,1)*2+(D.delta.to_numpy()>0).astype(int)
rows=[]
for yr in range(2011,2027):
 mask=train&(known>=cal.searchsorted(f'{yr}-01-01'))&(known<cal.searchsorted(f'{yr+1}-01-01'))
 for j,n in enumerate(flags):
  g=mask&F[:,j];o=mask&~F[:,j]
  if min(g.sum(),o.sum())<5:continue
  rows.append(dict(year=yr,pattern=n,n=g.sum(),other_n=o.sum(),win=Y[g].mean(),other_win=Y[o].mean(),big=B[g].mean(),other_big=B[o].mean(),stop=st[g].mean(),other_stop=st[o].mean(),mean=ret[g].mean(),other_mean=ret[o].mean()))
annual=pd.DataFrame(rows);annual.to_csv(R/'mrams_success_twosided_annual_patterns.csv',index=False)
summary=[]
for j,n in enumerate(flags):
 g=train&F[:,j];o=train&~F[:,j];z=annual[annual.pattern==n];summary.append(dict(pattern=n,n=g.sum(),other_n=o.sum(),win=Y[g].mean(),other_win=Y[o].mean(),big=B[g].mean(),other_big=B[o].mean(),stop=st[g].mean(),other_stop=st[o].mean(),mean=ret[g].mean(),other_mean=ret[o].mean(),years=len(z),win_up=(z.win>z.other_win).sum(),big_up=(z.big>z.other_big).sum(),return_up=(z['mean']>z.other_mean).sum()))
pd.DataFrame(summary).to_csv(R/'mrams_success_twosided_pattern_summary.csv',index=False)
# Daily prior-only memory: shrink towards context average, minimum support per group.
P=np.zeros((len(D),6));N=np.zeros(len(D),int);journal=[]
for i in np.unique(di[eligible]):
 ids=np.flatnonzero(train&(known<i));journal.append(dict(date=cal[i],resolved_samples=len(ids),win_rate=Y[ids].mean() if len(ids) else np.nan,big_rate=B[ids].mean() if len(ids) else np.nan))
 for r in np.flatnonzero(eligible&(di==i)):
  for offset,sub in [(0,ids),(3,ids[reg[ids]==reg[r]])]:
   if len(sub)<60:continue
   if offset:N[r]=len(sub)
   for t,y in enumerate([Y,B,T]):
    p=y[sub].mean();effects=[]
    for j in range(F.shape[1]):
     g=F[sub,j]==F[r,j];ng=g.sum();no=len(sub)-ng
     if min(ng,no)<15:continue
     d=(y[sub[g]].sum()+15*p)/(ng+15)-(y[sub[~g]].sum()+15*p)/(no+15);effects.append(d*min(1,ng/40,no/40))
    P[r,offset+t]=np.mean(effects) if effects else 0
features=['extension30','atr_pct','depth12','depth4','contraction','close_strength','pivot_extension','ret4','ret13','rs13','slope30','breadth','delta','score','momentum'];A=D[features].replace([np.inf,-np.inf],np.nan);pred=np.zeros((len(D),2));metrics=[]
for yr in range(2011,2027):
 start=cal.searchsorted(f'{yr}-01-01');end=cal.searchsorted(f'{yr+1}-01-01');tr=train&(known<start);te=eligible&(di>=start)&(di<end)
 if tr.sum()<100 or B[tr].sum()<10 or not te.any():continue
 for j,(name,y,est) in enumerate([('big_logistic',B,LogisticRegression(C=.1,max_iter=1000)),('return_ridge',T,Ridge(alpha=30))]):
  model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est);model.fit(A.loc[tr],y[tr]);pr=model.predict_proba(A.loc[te])[:,1] if j==0 else model.predict(A.loc[te]);pred[te,j]=pr-y[tr].mean();ids=np.flatnonzero(te);v=np.isfinite(ret[ids]);q=ids[v];metrics.append(dict(year=yr,model=name,train=tr.sum(),test=len(q),auc=roc_auc_score(B[q],pr[v]) if j==0 and len(np.unique(B[q]))>1 else np.nan,rank_corr=pd.Series(pr[v]).corr(pd.Series(ret[q]),method='spearman')))
pd.DataFrame(metrics).to_csv(R/'mrams_success_twosided_model_metrics.csv',index=False)
Z=D[['candidate_id','symbol','entry_session','signal_week','engine','score','extension30','atr_pct','depth12','momentum']].copy();Z['shadow_net_return']=ret;Z['shadow_exit_date']=pd.to_datetime(np.where(known>=0,cal.to_numpy()[known.clip(min=0)],np.datetime64('NaT')));Z['shadow_stop']=st;Z['training']=train;Z['eligible_refined']=eligible;Z['context_n']=N
for j,n in enumerate(['global_win','global_big','global_return','context_win','context_big','context_return']):Z[n]=P[:,j]
Z['big_logistic']=pred[:,0];Z['return_ridge']=pred[:,1]
for j,n in enumerate(flags):Z[n]=F[:,j]
Z[H].to_csv(R/'mrams_success_twosided_candidate_memory.csv.gz',index=False);pd.DataFrame(journal).to_csv(R/'mrams_success_twosided_daily_memory.csv',index=False)
print('PATTERNS',pd.DataFrame(summary).round(3).to_string(index=False),flush=True);print('TRAIN',train.sum(),'resolved',np.isfinite(ret).sum(),'big',B[train].sum(),'win',Y[train].sum(),flush=True)
src=(R/'mrams_failure_audit.py').read_text();exec(src[src.index('src=(R/'):src.index('week=cal.to_period')]);
weak=H&(D.breadth<.60)&(D.close_strength<.55);base_rank=rank-.2*weak
variants={'control':np.zeros(len(D))}
for j,n in enumerate(['global_win','global_big','global_return','context_win','context_big','context_return']):
 for w in [1.,2.,4.]:variants[f'{n}_{w}']=np.clip(w*P[:,j],-.2,.2)
for j,n in enumerate(['big_logistic','return_ridge']):
 for w in [.5,1.]:variants[f'{n}_{w}']=np.clip(w*pred[:,j],-.2,.2)
variants['context_joint']=np.clip(P[:,3]+P[:,5],-.2,.2);variants['global_joint']=np.clip(P[:,0]+P[:,2],-.2,.2);variants['context_win_big']=np.clip(P[:,3]+2*P[:,4],-.2,.2);variants['global_win_big']=np.clip(P[:,0]+2*P[:,1],-.2,.2)
periods={'continuous':('2011-01-01','2026-11-30'),'stress_fresh':('2024-10-01','2026-06-30'),'early_fresh':('2011-01-01','2018-12-31'),'middle_fresh':('2019-01-01','2023-12-31')};rows=[];trades=[];eqs=[]
for name,bonus in variants.items():
 for scope in ['H_only','all']:
  keep=(~H)|(D.extension30.to_numpy()<=.26);keep&=H if scope=='H_only' else True;ids=np.flatnonzero(keep);rk=base_rank+bonus*H;ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1))
  for pn,(ss,ee) in periods.items():
   aa=cal.searchsorted(ss);bb=cal.searchsorted(ee,side='right')
   for cost in ([.003,.006] if pn=='continuous' else [.003]):
    cv,ex,n,closed,turn,forced,logs=simlog(op,hi,lo,cl,mark,weeki,dates,s,off,wi[ids],k[ids],e[ids],av[ids],aa,bb,False,182,26,.10,3.,.30,5.,2.5,np.array([.25,.5,.75,1.]),.1,.4,mi,md,cost);q=np.r_[1e5,cv];t=pd.DataFrame(logs,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);t['candidate_id']=ids[t.r.astype(int)];hc=t[H[t.candidate_id]&t.net_return.notna()];rows.append(dict(model=name,scope=scope,period=pn,cost=cost,cagr=100*((q[-1]/q[0])**(365.25/(dates[bb-1]-dates[aa]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),H_closed=len(hc),H_stops=((hc.exit_code==0)&(hc.net_return<0)).sum(),H_win=(hc.net_return>0).sum(),H_big=(hc.net_return>=.30).sum(),H_mean=100*hc.net_return.mean(),final=q[-1]))
    if pn=='continuous' and cost==.003:
     eq=pd.Series(cv,index=cal[aa:bb]);eqs.append(pd.DataFrame(dict(model=name,scope=scope,date=eq.index,equity=cv)));t['model']=name;t['scope']=scope;t['symbol']=D.symbol.to_numpy()[t.candidate_id];t['engine']=D.engine.to_numpy()[t.candidate_id];t['entry_date']=cal[t.entry_i.astype(int)];trades.append(t)
     for label,st0,en in [('stress','2024-10-01','2026-06-30'),('2015-16','2015-01-01','2016-12-31'),('2018-19','2018-01-01','2019-12-31'),('covid_crash','2020-01-01','2020-03-31'),('covid_recovery','2020-04-01','2020-12-31')]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2012,2027)]:
      x=np.r_[eq.loc[eq.index<pd.Timestamp(st0)].iloc[-1],eq.loc[st0:en]];rows.append(dict(model=name,scope=scope,period=label,cost=cost,ret=100*(x[-1]/x[0]-1),dd=100*(x/np.maximum.accumulate(x)-1).min()))
 print('DONE',name,flush=True);pd.DataFrame(rows).to_csv(R/'mrams_success_twosided_backtests.csv',index=False)
pd.concat(trades).to_csv(R/'mrams_success_twosided_trades.csv.gz',index=False);pd.concat(eqs).to_csv(R/'mrams_success_twosided_equity.csv.gz',index=False);print('COMPLETE',len(variants)*2*5,flush=True)
