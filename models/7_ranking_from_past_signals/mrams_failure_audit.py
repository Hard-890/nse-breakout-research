from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from mrams_market_health import score_market
R=Path(__file__).resolve().parent
z=np.load(R/'mrams_extended_sim_inputs.npz');op,hi,lo,cl,mark,weeki,dates=[z[x] for x in ['op','hi','lo','cl','mark','weeki','dates']];idx=pd.DatetimeIndex(z['idx']);cal=pd.DatetimeIndex(z['cal']);symbols=z['symbols'];mergeidx=int(z['mergeidx']);mergeday=int(z['mergeday']);offset,wi,k,e,av=[z[x] for x in ['offset','wi','k','e','av']];di=np.repeat(np.arange(len(cal)),np.diff(offset));m=pd.read_csv(R/'mrams_extended_market_features_reconstructed.csv',index_col=0,parse_dates=True).reindex(idx);s=score_market(m).partial_score.to_numpy();end=cal.searchsorted('2026-11-30',side='right')
src=(R/'mrams_parameter_grid.py').read_text();src=src[src.index('@njit\ndef sim('):src.index('# Parameter choices.')];src=src.replace('def sim(','def simlog(').replace('forced=0','forced=0; logs=np.empty((len(k0),9)); enid=np.full(n,-1,np.int64)')
src=src.replace('v=qty[k]*o;cash+=v-cost*amt[k]','v=qty[k]*o; logs[enid[k],4]=i;logs[enid[k],5]=o;logs[enid[k],6]=(3 if pending[k] else 2 if dates[i]>=dates[entry[k]]+hold else 0 if o<=stop[k] else 1);logs[enid[k],7]=v/amt[k]-1-cost;cash+=v-cost*amt[k]')
src=src.replace('cash-=v;exposure+=v;turn+=v;entries+=1;','logs[entries,0]=r;logs[entries,1]=i;logs[entries,2]=o;logs[entries,3]=v;logs[entries,4:8]=np.nan;logs[entries,8]=s;enid[k]=entries;cash-=v;exposure+=v;turn+=v;entries+=1;')
src=src.replace('v=qty[k]*p;cash+=v-cost*amt[k]','v=qty[k]*p;logs[enid[k],4]=i;logs[enid[k],5]=p;logs[enid[k],6]=0 if l<=stop[k] else 1;logs[enid[k],7]=v/amt[k]-1-cost;cash+=v-cost*amt[k]')
src=src.replace('return curve,expos,entries,closed,turn,forced','return curve,expos,entries,closed,turn,forced,logs[:entries]');exec(src)
week=cal.to_period('W-FRI').end_time.normalize();C=pd.DataFrame(cl,index=week).groupby(level=0).last().reindex(idx);H=pd.DataFrame(hi,index=week).groupby(level=0).max().reindex(idx);L=pd.DataFrame(lo,index=week).groupby(level=0).min().reindex(idx);O=pd.DataFrame(op,index=week).groupby(level=0).first().reindex(idx);ma=C.rolling(30).mean();ret=C.pct_change(fill_method=None);rs=C.div(m.proxy,axis=0);tr=np.maximum(H-L,np.maximum((H-C.shift()).abs(),(L-C.shift()).abs()))/C.shift();p12=H.shift().rolling(12).max();p52=H.shift().rolling(52).max();pW=p12.copy()*np.nan;pE=pW.copy()
for n in [12,20,32,52]:
 p=H.shift().rolling(n).max();dep=1-L.shift().rolling(n).min()/p;base=(dep>=.06)&(dep<=.35);pW=pW.mask(base&(C>p)&(C.shift()<=p)&(C/p<=1.07),p);pE=pE.mask(base&(C<=p)&(C/p>=.90),p)
get=lambda x:x.to_numpy()[wi,k]
f={'extension30':get(C/ma-1),'slope30':get(ma/ma.shift(4)-1),'ret1':get(ret),'ret4':get(C/C.shift(4)-1),'ret13':get(C/C.shift(13)-1),'ret26':get(C/C.shift(26)-1),'ret52':get(C/C.shift(52)-1),'rs13':get(rs/rs.shift(13)-1),'mrs':get(rs/rs.rolling(52).mean()-1),'vol13':get(ret.rolling(13).std()),'atr_pct':av/get(C),'contraction':get(tr.shift().rolling(4).mean()/tr.shift().rolling(13).mean()),'close_strength':get((C-L)/(H-L).replace(0,np.nan)),'upper_wick':get((H-np.maximum(O,C))/(H-L).replace(0,np.nan)),'depth12':get(1-L.shift().rolling(12).min()/p12),'depth4':get(1-L.shift().rolling(4).min()/H.shift().rolling(4).max()),'momentum':get(((C/C.shift(26)-1)/ret.rolling(26).std()+(C/C.shift(52)-1)/ret.rolling(52).std())/2)}
piv=np.choose(e,[get(pE),get(p12),get(pW),get(p52)]);f['pivot_extension']=get(C)/piv-1
for col in ['breadth','delta','proxy_slope','vol','failure','net_highs']:f[col]=m[col].to_numpy()[wi]
f['score']=s[wi]
for j in range(4):f['engine_'+str(j)]=(e==j).astype(float)
F=pd.DataFrame(f).replace([np.inf,-np.inf],np.nan)
@njit
def labels(op,hi,lo,cl,di,k,end):
 n=len(k);y=np.full(n,np.nan);done=np.full(n,-1);r40=np.full(n,np.nan);mfe=np.full(n,np.nan);mae=np.full(n,np.nan);both=np.zeros(n,np.int64)
 for r in range(n):
  a=di[r];j=k[r]
  if a>=end or not np.isfinite(op[a,j]):continue
  p=op[a,j];mx=-1e9;mn=1e9;complete=True
  for t in range(a,min(a+40,end)):
   if not np.isfinite(cl[t,j]):complete=False;break
   mx=max(mx,hi[t,j]/p-1);mn=min(mn,lo[t,j]/p-1)
   if not np.isfinite(y[r]):
    if op[t,j]<=p*.9:y[r]=1;done[r]=t
    elif op[t,j]>=p*1.1:y[r]=0;done[r]=t
    elif lo[t,j]<=p*.9:y[r]=1;done[r]=t;both[r]=int(hi[t,j]>=p*1.1)
    elif hi[t,j]>=p*1.1:y[r]=0;done[r]=t
  if complete and a+40<=end:
   r40[r]=cl[a+39,j]/p-1;mfe[r]=mx;mae[r]=mn
   if not np.isfinite(y[r]):y[r]=0;done[r]=a+39
 return y,done,r40,mfe,mae,both
y,done,r40,mfe,mae,both=labels(op,hi,lo,cl,di,k,end);elig=np.isfinite(s[wi])&(s[wi]>=5)&(di<end);names=np.array(['Early Stage 2 watch','VCP','Weinstein','52-week high']);ledger=pd.DataFrame({'candidate_id':np.arange(len(k)),'symbol':symbols[k],'engine':names[e],'signal_week':idx[wi],'entry_session':cal[di.clip(max=len(cal)-1)],'gate_permitted':elig,'failure_40d':y,'label_known_date':pd.to_datetime(np.where(done>=0,cal.to_numpy()[done.clip(min=0)],np.datetime64('NaT'))),'return_40d':r40,'mfe_40d':mfe,'mae_40d':mae,'same_bar_ambiguous':both,'pivot_adjusted':piv});ledger=pd.concat([ledger,F],axis=1);ledger['year']=ledger.signal_week.dt.year
models={'logistic':lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=1000)), 'tree':lambda:HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=2,random_state=42)}
metrics=[];rejects={};coefs=[]
for nm,factory in models.items():
 p=np.full(len(k),np.nan);reject=np.zeros(len(k),bool)
 for year in range(2015,2027):
  start=pd.Timestamp(f'{year}-01-01');train=elig&np.isfinite(y)&(ledger.label_known_date<start).to_numpy()&(ledger.year<year).to_numpy();test=elig&(ledger.year==year).to_numpy()
  if train.sum()<100 or not test.any():continue
  model=factory();model.fit(F.loc[train],y[train]);p[test]=model.predict_proba(F.loc[test])[:,1];cut=np.quantile(model.predict_proba(F.loc[train])[:,1],.8);reject[test]=p[test]>=cut;valid=test&np.isfinite(y);rr=valid&reject
  metrics.append(dict(model=nm,year=year,train=train.sum(),n=valid.sum(),failure_rate=y[valid].mean(),auc=roc_auc_score(y[valid],p[valid]) if len(np.unique(y[valid]))>1 else np.nan,cutoff=cut,rejected=rr.sum(),rejected_fail=y[rr].sum(),retained_fail=y[valid&~reject].mean() if (valid&~reject).any() else np.nan))
  if nm=='logistic':coefs.append(pd.Series(model[-1].coef_[0],index=F.columns,name=year))
 rejects[nm]=reject;ledger[nm+'_prob']=p;ledger[nm+'_reject']=reject
ledger.to_csv(R/'mrams_failure_candidate_ledger.csv',index=False);pd.DataFrame(metrics).to_csv(R/'mrams_failure_model_metrics.csv',index=False);pd.DataFrame(coefs).to_csv(R/'mrams_failure_logistic_coefficients.csv')
def run(a,b,keep):
 ids=np.flatnonzero(keep);off=np.searchsorted(di[ids],np.arange(len(cal)+1));out=simlog(op,hi,lo,cl,mark,weeki,dates,s,off,wi[ids],k[ids],e[ids],av[ids],a,b,False,182,26,.10,3.,.30,5.,2.5,np.array([.25,.5,.75,1.]),.1,.4,mergeidx,mergeday,.003);cv,ex,*_,logs=out;logs[:,0]=ids[logs[:,0].astype(int)];return cv,ex,logs
trades=[];results=[];curves=[]
for nm,keep in [('control',np.ones(len(k),bool))]+[(n,~r) for n,r in rejects.items()]:
 for period,a,b in [('continuous',cal.searchsorted('2011-01-01'),end)]+[(str(yr),cal.searchsorted(f'{yr}-01-01'),min(end,cal.searchsorted(f'{yr+1}-01-01'))) for yr in range(2011,2027)]:
  cv,ex,logs=run(a,b,keep);q=np.r_[1e5,cv];results.append(dict(model=nm,period=period,return_pct=(q[-1]/q[0]-1)*100,dd_pct=(q/np.maximum.accumulate(q)-1).min()*100,entries=len(logs),exposure=ex.mean()*100));t=pd.DataFrame(logs,columns=['candidate_id','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score']);t['candidate_id']=t.candidate_id.astype(int);t['symbol']=symbols[k[t.candidate_id]];t['engine']=names[e[t.candidate_id]];t['signal_week']=idx[wi[t.candidate_id]];t['entry_date']=cal[t.entry_i.astype(int)];t['exit_date']=pd.to_datetime(np.where(t.exit_i.notna(),cal.to_numpy()[t.exit_i.fillna(0).astype(int)],np.datetime64('NaT')));t['exit_reason']=t.exit_code.map({0:'protective stop',1:'target',2:'time exit',3:'cash call / merger'});t['model']=nm;t['period']=period;t['negative_stop']=(t.exit_code==0)&(t.net_return<0);trades.append(t)
  if period=='continuous':
   curves.append(pd.DataFrame({'model':nm,'date':cal[a:b],'equity':cv,'exposure':ex}));eq=pd.Series(cv,index=cal[a:b]);
   for label,st,en in [('stress','2024-10-01','2026-06-30'),('H1_2026','2026-01-01','2026-06-30'),('2022','2022-01-01','2022-12-31'),('2015-16','2015-01-01','2016-12-31'),('2018-19','2018-01-01','2019-12-31'),('COVID crash','2020-01-01','2020-03-31'),('COVID recovery','2020-04-01','2020-12-31')]:
    x=eq.loc[st:en];q=np.r_[eq.loc[eq.index<pd.Timestamp(st)].iloc[-1],x];results.append(dict(model=nm,period='slice_'+label,return_pct=(q[-1]/q[0]-1)*100,dd_pct=(q/np.maximum.accumulate(q)-1).min()*100,entries=np.nan,exposure=np.nan))
t=pd.concat(trades,ignore_index=True);t.to_csv(R/'mrams_failure_trade_ledger.csv',index=False);res=pd.DataFrame(results);res.to_csv(R/'mrams_failure_portfolio_results.csv',index=False);pd.concat(curves).to_csv(R/'mrams_failure_equity.csv',index=False)
print('CANDIDATE ANNUAL',ledger[ledger.gate_permitted].groupby('year').failure_40d.agg(['count','sum','mean']).to_string());print('MODELS',pd.DataFrame(metrics).groupby('model').agg(n=('n','sum'),rejected=('rejected','sum'),rejected_fail=('rejected_fail','sum'),auc=('auc','mean')).to_string());print('PORTFOLIO',res.pivot(index='period',columns='model',values='return_pct').round(2).to_string());bad=t[(t.model=='control')&(t.period=='continuous')&t.negative_stop].copy();bad['year']=bad.entry_date.dt.year;print('FAILURES',bad.groupby('year').size().to_string());print('NEWS SAMPLE',bad.sort_values('net_return').groupby('year').head(1)[['year','symbol','entry_date','exit_date','net_return','engine']].sort_values('year').to_string(index=False));print('COEFS',pd.DataFrame(coefs).mean().sort_values().to_string())
