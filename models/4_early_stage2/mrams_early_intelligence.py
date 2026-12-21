from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
exec((R/'mrams_52w_research.py').read_text().split('audit=(R/')[0])
E=e==0;start=cal.searchsorted('2011-01-01');end=cal.searchsorted('2026-11-30',side='right')
@njit
def shadow(op,hi,lo,cl,di,k,e,av,wi,s,weeki,dates,start,end,mi,md):
 ret=np.full(len(k),np.nan);known=np.full(len(k),-1);st=np.full(len(k),np.nan)
 for r in range(len(k)):
  if e[r]!=0 and e[r]!=3:continue
  i=di[r];j=k[r]
  if i<start or i>=end or not np.isfinite(s[wi[r]]) or s[wi[r]]<5 or not np.isfinite(op[i,j]):continue
  p=op[i,j];stop=max(.01*p,p-max(3*av[r],.03*p)) if e[r]==0 else .9*p;peak=p;pending=False
  for t in range(i,end):
   o=op[t,j];pending=pending or (np.isfinite(s[weeki[t]]) and s[weeki[t]]<2.5) or (j==mi and dates[t]>=md)
   if not np.isfinite(o):continue
   v=np.nan;isstop=False
   if pending or dates[t]-dates[i]>=182:v=o
   elif o<=stop:v=o;isstop=True
   elif np.isfinite(cl[t,j]) and lo[t,j]<=stop:v=min(o,stop);isstop=True
   if np.isfinite(v):
    ret[r]=v/p-1-.003;known[r]=t;st[r]=(1. if isstop and ret[r]<0 else 0.);break
   if np.isfinite(cl[t,j]) and e[r]==0:
    peak=max(peak,hi[t,j]);stop=max(stop,peak-3*av[r])
 return ret,known,st
ret,known,st=shadow(op,hi,lo,cl,di,k,e,av,wi,s,weeki,dates,start,end,mi,md)
last={};train=np.zeros(len(D),bool)
for r in np.flatnonzero((E|H)&D.gate_permitted.to_numpy()&(di>=start)&(di<end)):
 key=(k[r],e[r]);prev=last.get(key,-1000)
 if di[r]-prev>=20:train[r]=True;last[key]=di[r]
train&=np.isfinite(ret)
flags={'low_ATR':D.atr_pct<=.07,'tight_4W':D.depth4<=.10,'shallow_12W':D.depth12<=.25,'contraction':D.contraction<=.85,'strong_close':D.close_strength>=.75,'low_extension':D.extension30<=.10,'RS_positive':D.rs13>0,'moderate_4W_gain':D.ret4<=.10,'near_pivot':D.pivot_extension>=-.03,'deep_tight':(D.depth12>.25)&(D.depth4<=.10),'contraction_strong_close':(D.contraction<=.85)&(D.close_strength>=.75),'low_ATR_tight':(D.atr_pct<=.07)&(D.depth4<=.10)}
F=np.column_stack(list(flags.values()));Y=np.column_stack([ret>0,ret>=.30,st,np.clip(ret,-.5,1.5)]).astype(float);reg=(s[wi]>=7).astype(int)*2+(D.delta.to_numpy()>0).astype(int)
rows=[]
for scope,mask in [('E',E),('H',H)]:
 for yr in ['all','2011-2018','2019-2023','2024-2026']+list(range(2011,2027)):
  if yr=='all': m=train&mask
  else:
   ss,ee=map(int,str(yr).split('-')) if '-' in str(yr) else (int(yr),int(yr));m=train&mask&(di>=cal.searchsorted(f'{ss}-01-01'))&(di<cal.searchsorted(f'{ee+1}-01-01'))
  for j,n in enumerate(flags):
   g=m&F[:,j];o=m&~F[:,j]
   if min(g.sum(),o.sum())<5:continue
   z=dict(scope=scope,period=yr,pattern=n,n=g.sum(),other_n=o.sum())
   for col,t in [('win',0),('big',1),('stop',2),('mean',3)]:z[col]=Y[g,t].mean() if t!=3 else ret[g].mean();z['other_'+col]=Y[o,t].mean() if t!=3 else ret[o].mean()
   rows.append(z)
pd.DataFrame(rows).to_csv(R/'mrams_early_pattern_evidence.csv',index=False)
print('E shadow',np.isfinite(ret[E]).sum(),'train',sum(train&E), 'win big stop mean',Y[train&E].mean(axis=0),flush=True)
P={n:np.zeros((len(D),4)) for n in ['transfer','native','pooled','context_native','context_pooled']}
for i in np.unique(di[E&D.gate_permitted.to_numpy()]):
 past=train&(known<i)
 for r in np.flatnonzero(E&(di==i)):
  for name,mask in [('transfer',H),('native',E),('pooled',E|H),('context_native',E&(reg==reg[r])),('context_pooled',(E|H)&(reg==reg[r]))]:
   ids=np.flatnonzero(past&mask)
   if len(ids)<60:continue
   prior=Y[ids].mean(axis=0);effects=[]
   for j in range(F.shape[1]):
    g=F[ids,j]==F[r,j];n=g.sum();m=len(ids)-n
    if min(n,m)<15:continue
    effects.append(((Y[ids[g]].sum(axis=0)+20*prior)/(n+20)-(Y[ids[~g]].sum(axis=0)+20*prior)/(m+20))*min(1,n/40,m/40))
   if effects:P[name][r]=np.mean(effects,axis=0)
Z=D[['candidate_id','symbol','engine','signal_week','entry_session']].copy();Z['return']=ret;Z['known_date']=pd.to_datetime(np.where(known>=0,cal.to_numpy()[known.clip(min=0)],np.datetime64('NaT')));Z['negative_stop']=st;Z['training']=train
for name,p in P.items():
 for j,n in enumerate(['win','big','stop','return']):Z[name+'_'+n]=p[:,j]
Z[E].to_csv(R/'mrams_early_candidate_memory.csv',index=False)
audit=(R/'mrams_failure_audit.py').read_text();exec(audit[audit.index('src=(R/'):audit.index('week=cal.to_period')])
base_rank=rank-.2*(H&(D.breadth<.60)&(D.close_strength<.55));variants={'control':np.zeros(len(D)),'drop_early':np.zeros(len(D))}
for name,p in P.items():
 for metric,v in [('win',p[:,0]),('upside',p[:,1]),('return',p[:,3]),('balanced',p[:,0]+p[:,1]-p[:,2])]:
  for w in [.5,1.]:variants[f'{name}_{metric}_{w}']=np.clip(w*v,-.2,.2)
periods={'full':('2011-01-01','2026-11-30'),'stress_fresh':('2024-10-01','2026-06-30'),'2011-18_fresh':('2011-01-01','2018-12-31'),'2019-23_fresh':('2019-01-01','2023-12-31')};out=[];trades=[]
for name,bonus in variants.items():
 for scope in ['all','E_only']:
  if scope=='E_only' and name=='drop_early':continue
  keep=(~H)|(D.extension30.to_numpy()<=.26);keep&=E if scope=='E_only' else True
  if name=='drop_early':keep&=~E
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
 pd.DataFrame(out).to_csv(R/'mrams_early_intelligence_results.csv',index=False)
pd.concat(trades).to_csv(R/'mrams_early_intelligence_trades.csv.gz',index=False);print('COMPLETE',flush=True)
