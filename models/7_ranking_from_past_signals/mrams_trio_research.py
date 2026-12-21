from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
R=Path(__file__).resolve().parent
src2=(R/'mrams_stock_exit_memory.py').read_text();exec(src2[:src2.index('# Reconstruct all completed')]);M=pd.read_csv(R/'mrams_stock_exit_profiles.csv.gz');fields=['q75_streak','q90_streak','q75_run_gain','q90_run_gain','q75_ema_ext','q90_ema_ext','mfe60','mean_3up_gain','mean_4up_gain','mean_next_after3','mean_next_after4','max_streak','ret3','ret4','ret5','mean_run_gain','pullback20','ema_touch20','next_down_after3','next_down_after4'];own=np.full((len(D),len(fields)),np.nan);pool=np.full_like(own,np.nan);nobs=np.zeros(len(D),int);r=M.candidate_id.to_numpy();own[r]=M[['own_'+f for f in fields]].to_numpy();pool[r]=M[['pool_'+f for f in fields]].to_numpy();nobs[r]=M.prior_episodes
S=P[:,3].copy(); F=L.analog_risk_difference.to_numpy(); FN=L.analog_context_n.to_numpy(); B=(own[:,6]-pool[:,6])*nobs/(nobs+5); B2=(own[:,3]-pool[:,3])*nobs/(nobs+5); good=keep&(N>=60)&(FN>=60)&(nobs>=3)&np.isfinite(B); G=np.column_stack([S>0,F<=.05,B>0]); code=G@np.array([4,2,1]); z=Z.reindex(D.candidate_id); ret=z.shadow_return.to_numpy();stop=z.stop.to_numpy();kn=cal.searchsorted(pd.to_datetime(z.known_date).fillna(pd.Timestamp('2099-01-01')));train=good&z.training.fillna(False).to_numpy(bool)&np.isfinite(ret); win=ret>0;big=ret>=.3; loss=ret<0
print('joined',good.sum(),train.sum(),flush=True)
rows=[];annual=[]
for mask in range(1,8):
 bits=np.flatnonzero([bool(mask&4),bool(mask&2),bool(mask&1)]); group=G[:,bits]@2**np.arange(len(bits)-1,-1,-1)
 for g in range(2**len(bits)):
  m=train&(group==g);q=ret[m];rows.append(dict(mask=mask,pattern=''.join('SFB'[j] for j in bits),state=format(g,f'0{len(bits)}b'),n=m.sum(),win=win[m].mean(),big=big[m].mean(),stop=stop[m].mean(),loss=loss[m].mean(),mean=q.mean(),median=np.median(q) if len(q) else np.nan))
  for y in range(2011,2027):
   a=m&(D.entry_session.dt.year==y);o=train&(group!=g)&(D.entry_session.dt.year==y)
   if min(a.sum(),o.sum())>=10:annual.append(dict(mask=mask,state=format(g,f'0{len(bits)}b'),year=y,n=a.sum(),other_n=o.sum(),mean=ret[a].mean(),other_mean=ret[o].mean(),win=win[a].mean(),other_win=win[o].mean(),stop=stop[a].mean(),other_stop=stop[o].mean()))
pd.DataFrame(rows).to_csv(R/'mrams_trio_patterns.csv',index=False);pd.DataFrame(annual).to_csv(R/'mrams_trio_annual_patterns.csv',index=False)
# For each decision date, only resolved prior observations; empirical shrinkage of cell return/win/stop/large, both marginal and joint.
Y=np.column_stack([np.clip(ret,-.30,1.5),win,big,stop]);A=np.zeros((len(D),8,4));support=np.zeros((len(D),8),int);prob=np.full((len(D),4),np.nan)
for day in np.unique(di[good]):
 ix=np.flatnonzero(train&(kn<day));te=np.flatnonzero(good&(di==day));
 if len(ix)<100:continue
 m=Y[ix].mean(0);prob[te]=m
 for mask in range(1,8):
  for cell in range(8):
   ii=ix[(code[ix]&mask)==(cell&mask)];tt=te[code[te]==cell];n=len(ii)
   if n<20 or not len(tt):continue
   A[tt,mask]=(Y[ii].sum(0)+40*m)/(n+40)-m;support[tt,mask]=n
# use exact prior control and separate ranking layers; 7 masks, each tested both with and without stock behavior exit.
ssrc=(R/'mrams_stock_exit_followup.py').read_text();ss=src2[src2.index('@njit\ndef simstock'):src2.index('# Shrink stock-specific')];ss=ss.replace('maxsell,require_support):','maxsell,require_support,gate):').replace('if mode>0 and length>0','allow=(gate==0 or (w>=0 and np.isfinite(exit_score[w]) and (exit_score[w]<6 if gate==1 else (w>=4 and exit_score[w]<exit_score[w-4]-.5) if gate==2 else (w>=4 and exit_score[w]<7 and exit_score[w]<exit_score[w-4]))))\n   if allow and mode>0 and length>0');exec(ss)
# Add per-stock entry-conditioned exit policy: avoid clipping high historical upside unless failure risk elevated; or target risky cells only.
ss2=ss.replace('def simstock(','def simtrio(').replace('require_support,gate):','require_support,gate,exit_policy):').replace('if allow and mode>0','if exit_policy[r] and allow and mode>0');exec(ss2)
exec(src2[src2.index('def th(kind)'):src2.index('\nperiods=',src2.index('def th(kind)'))]);base_rk=rk.copy(); zero=np.zeros(len(D));
models={'control':zero,'failure_direct':-np.where(good,F,0),'behavior_direct':np.clip(np.nan_to_num(B),-.1,.1),'S_F_direct':np.where(good,S-F,0),'S_B_direct':np.where(good,S+np.nan_to_num(B),0),'F_B_direct':np.where(good,-F+np.nan_to_num(B),0),'trio_direct':np.where(good,S-F+np.nan_to_num(B),0)}
for mask in range(1,8):
 for mult in [.5,1.]:models[f'cell_{mask}_return_{mult}']=np.clip(A[:,mask,0]*mult,-.1,.1)
for mult in [.5,1.]:
 models[f'trio_balanced_{mult}']=np.clip(mult*(A[:,7,0]+.25*A[:,7,1]+.25*A[:,7,2]-.25*A[:,7,3]),-.1,.1)
 models[f'trio_additive_{mult}']=np.clip(mult*A[:,[1,2,4],0].sum(1),-.1,.1)
 models[f'trio_interaction_{mult}']=np.clip(mult*(A[:,7,0]-A[:,[1,2,4],0].sum(1)),-.1,.1)
models['failure_analog_all']=-.5*F
models['sequence_failure']=np.clip(-A[:,7,3],-.1,.1)
periods={'full':('2011-01-01','2026-11-30'),'recent':('2024-01-01','2026-11-30'),'stress':('2024-10-01','2026-06-30'),'early':('2011-01-01','2018-12-31'),'middle':('2019-01-01','2023-12-31')};rows=[];windows=[];eqs=[];trades=[]
def run(name,bonus,policy,period,st,en,cost=.003,enabled=1):
 global ids,off
 rk=base_rk+bonus;ids=np.flatnonzero(keep);ids=ids[np.lexsort((ids,-rk[ids],di[ids]))];off=np.searchsorted(di[ids],np.arange(len(cal)+1));T=th('personal');a=cal.searchsorted(st);b=cal.searchsorted(en,side='right');cv,ex,ll,pl=simtrio(op,hi,lo,cl,mark,weeki,dates,s,protect,off,wi[ids],k[ids],streak,gain,ext,T,a,b,mi,md,cost,2 if enabled else 0,.20,.025,.05,.075,3,1,policy[ids]);q=np.r_[1e5,cv];t=pd.DataFrame(ll,columns=['r','entry_i','entry_price','invested','exit_i','exit_price','exit_code','net_return','entry_score','partial_fraction','total_proceeds','partial_proceeds_open','remaining_market_value']);t['candidate_id']=ids[t.r.astype(int)];c=t[t.net_return.notna()];rec=dict(model=name,period=period,cost=cost,cagr=100*((q[-1]/q[0])**(365.25/(dates[b-1]-dates[a]))-1),ret=100*(q[-1]/q[0]-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),final=q[-1],entries=len(t),closed=len(c),win_rate=100*(c.net_return>0).mean(),loss_rate=100*(c.net_return<0).mean(),stop_rate=100*((c.exit_code==0)&(c.net_return<0)).mean(),big=(c.net_return>=.3).sum(),mean_return=100*c.net_return.mean(),partial_orders=len(pl),exposure=100*ex.mean());rows.append(rec)
 if period=='full' and cost==.003:
  eq=pd.Series(cv,index=cal[a:b]);m=eq.resample('ME').last();m=pd.concat([pd.Series([1e5],index=[pd.Timestamp('2010-12-31')]),m]);v=100*((m/m.shift(120))**.1-1);v=v.dropna();rec.update(rolling10_min=v.min(),rolling10_median=v.median(),rolling10_max=v.max(),rolling10_ge20=(v>=20).mean()*100,rolling10_n=len(v));windows.extend(dict(model=name,end=d,cagr=x) for d,x in v.items());eqs.append(pd.DataFrame(dict(model=name,date=eq.index,equity=cv,exposure=ex)));t['model']=name;t['symbol']=D.symbol.to_numpy()[t.candidate_id];t['entry_date']=cal[t.entry_i.astype(int)];trades.append(t)
 return rec
allp=np.ones(len(D),bool);policies={'all':allp,'risk_or_weak_runway':~good|(~G[:,1])|(~G[:,2]),'protect_high_runway':~good|(~G[:,2]),'risk_only':~good|(~G[:,1]),'weak_success_or_risk':~good|(~G[:,0])|(~G[:,1])}
for name,bonus in models.items():
 for pn,(st,en) in periods.items():run(name,bonus,allp,pn,st,en)
 print(name,[(x['period'],round(x['cagr'],3)) for x in rows[-5:]],flush=True)
# Joint exit ablation and conditional exits for fixed and best initial joint-ranking models.
full=pd.DataFrame(rows).query("period=='full'").sort_values('cagr',ascending=False);tops=list(full.model.head(4));
for name in dict.fromkeys(['control','trio_direct','trio_balanced_1.0']+tops):
 for pn,(st,en) in periods.items():
  run(name+'__no_booking',models[name],allp,pn,st,en,enabled=0)
  for pn2,pol in policies.items():
   if pn2!='all':run(name+'__'+pn2,models[name],pol,pn,st,en)
 print('exit',name,flush=True)
res=pd.DataFrame(rows);best=res.query("period=='full'").sort_values('cagr',ascending=False).head(5).model.tolist();
for name in dict.fromkeys(['control']+best):
 bn,_,pol=name.partition('__');policies['no_booking']=allp
 for c in [.006,.01]:run(name,models[bn],policies[pol or 'all'],'full','2011-01-01','2026-11-30',c,enabled=int(pol!='no_booking'))
 for y in range(2011,2017):run(name,models[bn],policies[pol or 'all'],f'fresh10_{y}',f'{y}-01-01',f'{y+9}-12-31',enabled=int(pol!='no_booking'))
res=pd.DataFrame(rows);res.to_csv(R/'mrams_trio_backtests.csv',index=False);pd.DataFrame(windows).to_csv(R/'mrams_trio_rolling10.csv',index=False);pd.concat(eqs).to_csv(R/'mrams_trio_equity.csv.gz',index=False);pd.concat(trades).to_csv(R/'mrams_trio_trades.csv.gz',index=False);out=D[['candidate_id','symbol','entry_session']].copy();out['success_uplift']=S;out['failure_uplift']=F;out['behavior_relative_mfe']=B;out['support']=good;out['cell']=code;out['resolved_training']=train;out['shadow_return']=ret;out['shadow_stop']=stop;out['known_date']=z.known_date;out['joint_return_uplift']=A[:,7,0];out['joint_stop_uplift']=A[:,7,3];out['joint_support']=support[:,7];out[keep].to_csv(R/'mrams_trio_memory.csv.gz',index=False);print('DONE',len(res),res.query("period=='full' and cost==.003").nlargest(10,'cagr').to_string(index=False),flush=True)
