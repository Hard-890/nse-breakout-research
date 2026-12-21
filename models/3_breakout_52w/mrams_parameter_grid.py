from pathlib import Path
import os, gc, json, itertools
import numpy as np, pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
os.chdir(R)
# Same feature construction and corporate-action correction as frozen engine.
source=(R/'stage2_experiment2.py').read_text().split('# Daily execution with actual')[0]
source=source.replace(' d=d[good].sort_values'," d.loc[(d['isin']=='INE199A01012') & (d.symbol=='PGHL'),'symbol']='MERCK';d=d[good].sort_values")
exec(source)
keys=['V4 early watch','VCP proxy','Weinstein proxy','52W high']
atr=(tr*C.shift()).rolling(13).mean()
# Candidate variants: one change per existing condition or removal of an engine.
base=[strategies[k] for k in keys]
variants={'base':base}
def add(name,i,mask):
 z=base.copy();z[i]=mask;variants[name]=z
for i,k in enumerate(keys):add('drop_'+str(i),i,base[i]&False)
for q in [.75,.95]:add('early_vc_'+str(q),0,valid&pre&emerging&prevweak&(rsh>=.95)&(e13>0)&(vc<=q)&(dist<=.20))
for q in [.9,.98]:add('early_rs_'+str(q),0,valid&pre&emerging&prevweak&(rsh>=q)&(e13>0)&(vc<=.85)&(dist<=.20))
for q in [.15,.25]:add('early_ext_'+str(q),0,valid&pre&emerging&prevweak&(rsh>=.95)&(e13>0)&(vc<=.85)&(dist<=q))
for q in [.08,.12]:add('vcp_range_'+str(q),1,valid&trend&(C>high12)&(r4<=q)&(r4<r4.shift(4)*.8)&(r12<=.35)&(vc<=.85)&(dist<=.25))
for q in [.7,.9]:add('vcp_contract_'+str(q),1,valid&trend&(C>high12)&(r4<=.1)&(r4<r4.shift(4)*q)&(r12<=.35)&(vc<=.85)&(dist<=.25))
for q in [1.5,2.5]:add('wein_volume_'+str(q),2,valid&br&trend&(rv>=q)&(MRS>0)&(dist<=.25))
for q in [.2,.25,.35,.4]:add('high_ext_'+str(q),3,valid&trend&(C>high52)&(dist<=q))
for q in [39,65]:add('high_lookback_'+str(q),3,valid&trend&(C>H.shift().rolling(q).max())&(dist<=.3))
for q in [.2,.3]:
 add('wein_ext_'+str(q),2,valid&br&trend&(rv>=2)&(MRS>0)&(dist<=q))
 add('vcp_ext_'+str(q),1,valid&trend&(C>high12)&(r4<=.1)&(r4<r4.shift(4)*.8)&(r12<=.35)&(vc<=.85)&(dist<=q))
for q in [.8,.9]:add('vcp_vc_'+str(q),1,valid&trend&(C>high12)&(r4<=.1)&(r4<r4.shift(4)*.8)&(r12<=.35)&(vc<=q)&(dist<=.25))
for q in [2,4]:add('early_weak_'+str(q),0,valid&pre&emerging&((C.shift(1)<=ma.shift(1)*1.05).rolling(12).sum()>=q)&(rsh>=.95)&(e13>0)&(vc<=.85)&(dist<=.20))
# Same rank universe, alternative ranking formula (no added input).
rank26=((C/C.shift(26)-1)/ret.rolling(26).std()).where(liquid).rank(axis=1,pct=True)
rank52=((C/C.shift(52)-1)/ret.rolling(52).std()).where(liquid).rank(axis=1,pct=True)
rank13=((C/C.shift(13)-1)/ret.rolling(13).std()).where(liquid).rank(axis=1,pct=True)
# Liquidity change must also recalc benchmark, relative strength etc; excluded here, not silently approximated.
union=np.zeros(C.shape,dtype=bool)
for masks in variants.values():
 for m in masks:union|=m.to_numpy()
window=(idx>=pd.Timestamp('2019-03-01'))&(idx<=pd.Timestamp('2025-12-26'))
union &= window[:,None]; symbols=C.columns[union.any(axis=0)].tolist(); colids=C.columns.get_indexer(symbols);print('universe',len(symbols),'variants',len(variants),flush=True)
d=pd.concat(daily,ignore_index=True);del daily;cal=pd.DatetimeIndex(sorted(d.date.unique()));d=d[d.symbol.isin(symbols)]
pan=[d.pivot(index='date',columns='symbol',values=k).reindex(index=cal,columns=symbols).to_numpy() for k in ['open','high','low','close']];del d;gc.collect()
op,hi,lo,cl=pan;mark=pd.DataFrame(cl).ffill().to_numpy();lastobs=np.maximum.accumulate(np.where(np.isfinite(cl),np.arange(len(cal))[:,None],-100000),axis=0);mark=np.where(np.arange(len(cal))[:,None]-lastobs>20,0,mark)
weeki=idx.searchsorted(cal,side='left')-1; dates=cal.to_numpy(dtype='datetime64[D]').astype(np.int64); mergeidx=symbols.index('TATACOFFEE') if 'TATACOFFEE' in symbols else -1; mergeday=int(np.datetime64('2023-12-29','D').astype(int)); atrs=atr.to_numpy()[:,colids]; ranks=[r.to_numpy()[:,colids] for r in [rank,rank26,rank52,rank13]]
# Weekly score variants, preserving the existing five factor inputs and score scale.
from mrams_market_health import score_market
m=pd.read_csv(R/'stage2_exp3_market_features.csv',parse_dates=['signal_week']).set_index('signal_week').reindex(idx)
sm=score_market(m); score0=pd.read_csv(R/'mrams_market_scores.csv',parse_dates=['signal_week']).set_index('signal_week').partial_score.reindex(idx).to_numpy(); assert np.allclose(sm.partial_score,score0,equal_nan=True)
pts=sm[['points_breadth','points_trend','points_survival','points_realized_vol','points_new_highs']].to_numpy()/np.array([2,1.5,1,1,.5]); scores={'base':score0}
for n,w in {'equal':[1,1,1,1,1],'breadth_heavy':[3,1.5,1,1,.5],'trend_heavy':[2,2.5,1,1,.5],'vol_heavy':[2,1.5,1,2,.5],'no_survival':[2,1.5,0,1,.5],'no_new_highs':[2,1.5,1,1,0],'no_trend':[2,0,1,1,.5]}.items():
 w=np.array(w);scores[n]=(pts[:,w>0]*w[w>0]).sum(axis=1)*10/w.sum()
for shift in [.1,.2]:
 # Relative changes to breadth ramps only.
 def ramp(x,a,b):return np.clip((x-a)/(b-a),0,1)
 for sign in [-1,1]:
  p=pts.copy();p[:,0]=(ramp(m.breadth,.2+sign*shift/2,.7+sign*shift/2)+ramp(m.delta,-.15* (1+sign*shift),.15*(1+sign*shift)))/2;scores[f'breadth_ramp_{sign*shift:+.1f}']=(p*np.array([2,1.5,1,1,.5])).sum(axis=1)*10/6
# Cache candidates sorted per date for each variant/rank. Dedup by existing priority.
def candidates(v='base',r=0):
 masks=variants[v];eng=np.full((len(idx),len(symbols)),-1,np.int8)
 for j,ma_ in enumerate(masks):
  z=ma_.to_numpy()[:,colids];eng[(eng<0)&z]=j
 good=(eng>=0)&np.isfinite(atrs)&np.isfinite(ranks[0])&np.isfinite(ranks[r])&window[:,None]; wi,k=np.where(good);di=cal.searchsorted(idx[wi],side='right'); order=np.lexsort((k,-ranks[r][wi,k],di));wi,k,di=wi[order],k[order],di[order];ee=eng[wi,k];aa=atrs[wi,k];offset=np.searchsorted(di,np.arange(len(cal)+1));return (offset.astype(np.int64),wi.astype(np.int64),k.astype(np.int64),ee.astype(np.int64),aa)
cache={};
@njit
def sim(op,hi,lo,cl,mark,weeki,dates,score,offset,wi0,k0,e0,av0,a,b,growth,hold,cool,stop_pct,atr_mult,vtarget,halt,ccall,ladder,allocation,capgrowth,mergeidx,mergeday,cost):
 n=op.shape[1];qty=np.zeros(n);stop=np.zeros(n);target=np.zeros(n);peak=np.zeros(n);atr0=np.zeros(n);entry=np.zeros(n,np.int64);eng=np.zeros(n,np.int64);pending=np.zeros(n,np.bool_);last=np.full(n,-999,np.int64);amt=np.zeros(n);active=np.empty(n,np.int64);na=0;cash=1e5;milestone=not growth;curve=np.empty(b-a);expos=np.empty(b-a);entries=0;closed=0;turn=0.;forced=0
 for i in range(a,b):
  wi=weeki[i];s=score[wi] if wi>=0 else np.nan;cap=0.;cc=np.isfinite(s) and s<ccall
  if np.isfinite(s) and s>=halt:cap=ladder[0] if s<6 else ladder[1] if s<7 else ladder[2] if s<8 else ladder[3]
  j=0
  while j<na:
   k=active[j];o=op[i,k]
   if cc or (k==mergeidx and dates[i]>=mergeday):pending[k]=True
   if np.isfinite(o) and (pending[k] or dates[i]>=dates[entry[k]]+hold or o<=stop[k] or o>=target[k]):
    v=qty[k]*o;cash+=v-cost*amt[k];turn+=v;closed+=1;forced+=int(pending[k]);qty[k]=0;na-=1;active[j]=active[na];continue
   j+=1
  exposure=0.
  for j in range(na):
   k=active[j];p=op[i,k] if np.isfinite(op[i,k]) else mark[i-1,k] if i else np.nan
   if not np.isfinite(p):p=amt[k]/qty[k]
   exposure+=qty[k]*p
  eq=cash+exposure
  for r in range(offset[i],offset[i+1]):
   k=k0[r];o=op[i,k];maxpos=10 if milestone else 2
   if wi0[r]<weeki[a]+1 or cap<=0 or (k==mergeidx and dates[i]>=mergeday) or qty[k]>0 or na>=maxpos or wi0[r]-last[k]<cool or not np.isfinite(o):continue
   desired=eq*(allocation if milestone else capgrowth);v=min(desired,cash/(1+cost),max(0,cap*eq-exposure))
   if v<1000:continue
   e=e0[r];st=max(.01*o,o-max(atr_mult*av0[r],.03*o) if e==0 else o*(1-stop_pct));ta=o*(1+vtarget) if e==1 else np.inf
   cash-=v;exposure+=v;turn+=v;entries+=1;last[k]=wi0[r];qty[k]=v/o;amt[k]=v;stop[k]=st;target[k]=ta;peak[k]=o;atr0[k]=av0[r];entry[k]=i;eng[k]=e;pending[k]=False;active[na]=k;na+=1
  j=0
  while j<na:
   k=active[j];o=op[i,k];h=hi[i,k];l=lo[i,k];c=cl[i,k]
   if not np.isfinite(c):j+=1;continue
   p=np.nan
   if l<=stop[k]:p=min(o,stop[k])
   elif h>=target[k]:p=max(o,target[k])
   if np.isfinite(p):
    v=qty[k]*p;cash+=v-cost*amt[k];turn+=v;closed+=1;qty[k]=0;na-=1;active[j]=active[na];continue
   peak[k]=max(peak[k],h)
   if eng[k]==0:stop[k]=max(stop[k],peak[k]-atr_mult*atr0[k])
   j+=1
  val=0.
  for j in range(na):
   k=active[j];val+=qty[k]*mark[i,k]
  eq=cash+val;curve[i-a]=eq;expos[i-a]=val/eq
  if eq>=200000:milestone=True
 return curve,expos,entries,closed,turn,forced
# Parameter choices. First one-factor perturbations, then bounded factorial grid (hold/stop/target/score/exposure).
basecfg=dict(v='base',rank=0,score='base',hold=182,cool=26,stop=.10,atr=3.,target=.30,halt=5.,cash=2.5,ladder=(.25,.5,.75,1.),alloc=.10,gcap=.40,cost=.003)
configs=[('baseline',basecfg.copy())]
def cfg(name,**kw):configs.append((name,{**basecfg,**kw}))
for v in variants:
 if v!='base':cfg(v,v=v)
for k,vals in {'rank':[1,2,3],'score':[s for s in scores if s!='base'],'hold':[143,150,156,162,168,175,189,195,208],'cool':[4,13,39],'stop':[.07,.08,.09,.105,.11,.115,.12,.125,.13,.14,.15],'atr':[2,2.5,3.5,4],'target':[.20,.25,.35,.40,.50,10.],'halt':[4.5,5.5,6.],'cash':[1.5,3.5],'ladder':[(.2,.4,.6,.8),(.35,.55,.8,1.),(.5,.75,1.,1.)],'alloc':[.075,.125,.15],'gcap':[.30,.35,.45,.50],'cost':[.006]}.items():
 for val in vals:cfg(f'{k}={val}',**{k:val})
# Limited joint grid chosen before observing results. No new indicators.
for h,st,t in itertools.product([150,182],[.08,.10,.12],[.25,.30,.40]):
 if (h,st,t)==(182,.10,.30):continue
 cfg(f'joint_h{h}_s{st}_t{t}',hold=h,stop=st,target=t)
for h,at,ra in itertools.product([150,182],[2.5,3.5],[1,2]):cfg(f'joint_h{h}_atr{at}_rank{ra}',hold=h,atr=at,rank=ra)
for h,sc,ld in itertools.product([150,182],['breadth_heavy','no_survival'],[(.25,.5,.75,1.),(.35,.55,.8,1.)]):cfg(f'joint_h{h}_{sc}_{ld}',hold=h,score=sc,ladder=ld)
# Neighbourhoods around the preliminary candidates: explicitly post-selection exploratory.
for h,st in itertools.product([175,182,189],[.105,.11,.115,.12,.125,.13,.14,.15]):cfg(f'near_growth_h{h}_s{st}',hold=h,stop=st)
for h,at in itertools.product([143,150,156,162],[2.5,3.,3.5]):cfg(f'near_rank52_h{h}_atr{at}',hold=h,atr=at,rank=2)
for h,sc in itertools.product([143,150,156,162],['breadth_heavy','base']):cfg(f'near_breadth_h{h}_{sc}',hold=h,score=sc)
periods={'2019-23':('2019-03-01','2023-12-29'),'2024-25':('2024-01-01','2025-12-31'),'continuous':('2019-03-01','2025-12-31')}
results=[]; eqrows=[];
for n,(name,cfg_) in enumerate(configs):
 key=(cfg_['v'],cfg_['rank']);cand=cache.get(key)
 if cand is None:cand=candidates(*key);cache[key]=cand
 for per,(start,end) in periods.items():
  a,b=cal.searchsorted(pd.Timestamp(start)),cal.searchsorted(pd.Timestamp(end),side='right')
  for growth in [False,True]:
   curve,ex,ent,closed,turn,forced=sim(op,hi,lo,cl,mark,weeki,dates,scores[cfg_['score']],*cand,a,b,growth,cfg_['hold'],cfg_['cool'],cfg_['stop'],cfg_['atr'],cfg_['target'],cfg_['halt'],cfg_['cash'],np.array(cfg_['ladder']),cfg_['alloc'],cfg_['gcap'],mergeidx,mergeday,cfg_['cost'])
   if per=='continuous':eqrows.append(pd.DataFrame({'name':name,'allocation':'growth' if growth else 'original','date':cal[a:b],'equity':curve,'exposure':ex}))
   xx=np.r_[100000,curve];rr=xx[1:]/xx[:-1]-1;years=(dates[b-1]-dates[a])/365.25
   results.append(dict(name=name,period=per,allocation='growth' if growth else 'original',cagr=(xx[-1]/1e5)**(1/years)-1,final=xx[-1],dd=(xx/np.maximum.accumulate(xx)-1).min(),sharpe=rr.mean()/rr.std()*np.sqrt(252),exposure=ex.mean(),entries=ent,closed=closed,turnover=turn/1e5,forced=forced,**{k:str(v) for k,v in cfg_.items()}))
 if n%10==0:print('progress',n+1,'/',len(configs),name,flush=True)
 pd.DataFrame(results).to_csv(R/'mrams_parameter_grid_results.csv',index=False)
pd.concat(eqrows,ignore_index=True).to_csv(R/'mrams_parameter_grid_equity.csv.gz',index=False,compression='gzip');print('DONE',len(results),flush=True)
