from pathlib import Path
R=Path(__file__).resolve().parent
# Reuse original feature construction, not its outcome-filtered trade list.
source=(R/'stage2_experiment2.py').read_text().split('# Daily execution with actual')[0]
# Same ISIN across symbol rename: use an internal continuous identifier.
source=source.replace(" d=d[good].sort_values"," d.loc[(d['isin']=='INE199A01012') & (d.symbol=='PGHL'),'symbol']='MERCK';d=d[good].sort_values")
exec(source)
import gc
keys=['V4 early watch','VCP proxy','Weinstein proxy','52W high']
atr=(tr*C.shift()).rolling(13).mean()
def pct(x):return x.where(liquid).rank(axis=1,pct=True)
quality=.35*rank+.25*pct(e13)+.15*pct(accel)+.15*pct(-vc)+.10*pct(-dist)
rows=[];seen=set()
for name in keys:
 for r,k in zip(*np.where(strategies[name].to_numpy())):
  if (r,k) in seen or not np.isfinite(atr.iat[r,k]) or not np.isfinite(rank.iat[r,k]):continue
  seen.add((r,k));rows.append((idx[r],C.columns[k],name,float(rank.iat[r,k]),float(quality.iat[r,k]),float(atr.iat[r,k]),float(C.iat[r,k]),r))
sig=pd.DataFrame(rows,columns=['week','symbol','strategy','rank','quality','atr','signal_close','wi']);sig=sig[sig.week.between('2019-03-01','2025-06-27')];symbols=sorted(sig.symbol.unique());print('raw candidates',len(sig),'symbols',len(symbols),flush=True)
wr=ret[symbols].to_numpy();wa=atr[symbols].to_numpy();wm=ma[symbols].to_numpy();d=pd.concat(daily,ignore_index=True);del daily
cal=pd.DatetimeIndex(sorted(d.date.unique()));d=d[d.symbol.isin(symbols)];pan=[d.pivot(index='date',columns='symbol',values=k).reindex(index=cal,columns=symbols).to_numpy() for k in ['open','high','low','close']];del d;gc.collect()
op,hi,lo,cl=pan;mark=pd.DataFrame(cl).ffill().to_numpy();lastobs=np.maximum.accumulate(np.where(np.isfinite(cl),np.arange(len(cal))[:,None],-100000),axis=0);mark=np.where(np.arange(len(cal))[:,None]-lastobs>20,0,mark);ix={s:i for i,s in enumerate(symbols)};sig['k']=sig.symbol.map(ix);sig['di']=cal.searchsorted(sig.week,side='right');score=pd.read_csv(R/'mrams_market_scores.csv',parse_dates=['signal_week']).set_index('signal_week').partial_score.reindex(idx).to_numpy();weeki=idx.searchsorted(cal,side='left')-1
configs=[('MRAMS baseline',()),('One stock until 2L',('one',)),('Profit funded diversification',('profit',)),('Two stocks until 2L',('two',)),('Three stocks until 2L',('three',)),('Two then four then ten',('two','step')),('Two stocks until 1.5L',('two','early')),('Two stocks 40% cap',('two','forty')),('Two stocks realised 2L',('two','realised'))]
results=[];ledger=[];equities=[];blocks=[]
for per,(start,cut,end) in {**{f'{y}-{y+1}':(f'{y}-03-01' if y==2019 else f'{y}-01-01',f'{y+1}-06-30',f'{y+1}-12-31') for y in range(2019,2025)},'continuous':('2019-03-01','2025-06-27','2025-12-31')}.items():
 a,b=cal.searchsorted(pd.Timestamp(start)),cal.searchsorted(pd.Timestamp(end),side='right');u=sig[sig.week.between(start,cut)];groups={i:list(g.itertuples()) for i,g in u.groupby('di')}
 for name,flags in configs:
  cash=1e5;active={};last={};curve=[];expos=[];pnls=[];blocked={};count=forced=0;turn=0.; milestone=None; mid_milestone=None; peak_concentration=0.; positions=[]
  def block(reason):blocked[reason]=blocked.get(reason,0)+1
  def sell(k,p,reason):
   global cash,turn,forced
   z=active.pop(k);v=z['qty']*p;net=v-z['amt']-.003*z['amt'];cash+=v-.003*z['amt'];turn+=v;pnls.append(net);forced+=reason=='cash call';ledger.append((per,name,symbols[k],z['strategy'],str(cal[z['entry']].date()),str(cal[i].date()),z['price'],p,z['amt'],net,reason,z['health']))
  for i in range(a,b):
   wi=weeki[i];s=score[wi] if wi>=0 else np.nan;cap=0 if not np.isfinite(s) or s<5 else .25 if s<6 else .5 if s<7 else .75 if s<8 else 1.;cc=np.isfinite(s) and s<2.5
   if 'half' in flags:cap*=.5
   diversified=not flags or milestone is not None
   for k,z in list(active.items()):
    if cc:z['pending']='cash call'
    if symbols[k]=='TATACOFFEE' and cal[i]>=pd.Timestamp('2023-12-29'):z['pending']='announced corporate action'
    o=op[i,k]
    if not np.isfinite(o):continue
    if z['pending']:sell(k,o,z['pending']);continue
    if 'dyn' not in flags and cal[i]>=cal[z['entry']]+pd.Timedelta(days=182):sell(k,o,'time');continue
    if o<=z['stop']:sell(k,o,'stop gap');continue
    if o>=z['target']:sell(k,o,'target gap');continue
   def value(k,z):
    p=op[i,k] if np.isfinite(op[i,k]) else mark[i-1,k] if i else z['price'];return z['qty']*(p if np.isfinite(p) else z['price'])
   exposure=sum(value(k,z) for k,z in active.items());equity=cash+exposure
   for r in sorted(groups.get(i,[]),key=lambda r:(-(r.quality if 'rank' in flags and np.isfinite(r.quality) else r.rank),r.symbol)):
    k=r.k;o=op[i,k]
    if cap<=0:block('market');continue
    if r.symbol=='TATACOFFEE' and cal[i]>=pd.Timestamp('2023-12-29'):block('announced corporate action');continue
    maxpos=10 if diversified else 1 if 'one' in flags else (4 if 'step' in flags and mid_milestone is not None else 2) if 'two' in flags else 3 if 'three' in flags else 5
    if k in active or len(active)>=maxpos:block('positions');continue
    if r.wi-last.get(k,-999)<(4 if 'short' in flags else 26):block('cooldown');continue
    if not np.isfinite(o):block('no open');continue
    if 'gap' in flags and o/r.signal_close>1.05:block('gap');continue
    stop=max(.01*o,o-max(3*r.atr,.03*o) if r.strategy==keys[0] else o*.90);target=o*1.30 if r.strategy==keys[1] and 'dyn' not in flags else np.inf
    core=False
    if diversified: desired=.1*equity
    elif 'profit' in flags:
     core=not any(z.get('core',False) for z in active.values())
     if core: desired=min(50000 if 'corehalf' in flags else 100000,equity)
     else:
      profit_budget=max(0,sum(pnls)); satellite_value=sum(value(kk,z) for kk,z in active.items() if not z.get('core',False)); desired=min(25000,max(0,profit_budget-satellite_value))
    else: desired=equity*min(1/maxpos,.4 if 'forty' in flags else 1)
    amt=min(desired,cash/1.003,max(0,cap*equity-exposure))
    if 'risk' in flags:
     used=sum(max(0,value(kk,z)-z['qty']*z['stop']) for kk,z in active.items());amt=min(amt,.0075*equity/(1-stop/o),max(0,.05*equity-used)/(1-stop/o))
    if 'corr' in flags:
     x=wr[max(0,r.wi-25):r.wi+1,k];correlated=0
     for kk,z in active.items():
      y=wr[max(0,r.wi-25):r.wi+1,kk];g=np.isfinite(x)&np.isfinite(y)
      if g.sum()>=20 and np.std(x[g])>0 and np.std(y[g])>0 and np.corrcoef(x[g],y[g])[0,1]>=.7:correlated+=value(kk,z)
     amt=min(amt,max(0,.30*equity-correlated))
    if amt<1000:block('size');continue
    cash-=amt;exposure+=amt;turn+=amt;count+=1;last[k]=r.wi;active[k]={'qty':amt/o,'price':o,'amt':amt,'entry':i,'strategy':r.strategy,'stop':stop,'target':target,'peak':o,'atr':r.atr,'health':s,'pending':None,'core':core}
   for k,z in list(active.items()):
    o,h,l,c=[p[i,k] for p in pan]
    if not np.isfinite(c):continue
    if l<=z['stop']:sell(k,min(o,z['stop']),'stop');continue
    if h>=z['target']:sell(k,max(o,z['target']),'target');continue
    z['peak']=max(z['peak'],h)
    if 'dyn' in flags:
     av=wa[wi,k] if wi>=0 else np.nan
     if np.isfinite(av):z['stop']=max(z['stop'],z['peak']-3*av)
     if i+1<b and weeki[i+1]>wi and np.isfinite(wm[weeki[i+1],k]) and c<wm[weeki[i+1],k]:z['pending']='trend exit'
    elif z['strategy']==keys[0]:z['stop']=max(z['stop'],z['peak']-3*z['atr'])
   val=sum(z['qty']*mark[i,k] for k,z in active.items());eq=cash+val;curve.append(eq);expos.append(val/eq);positions.append(len(active));peak_concentration=max(peak_concentration,max([z['qty']*mark[i,k]/eq for k,z in active.items()]+[0]));
   if 'step' in flags and mid_milestone is None and eq>=150000:mid_milestone=str(cal[i].date())
   if flags and milestone is None and (100000+sum(pnls) if 'realised' in flags else eq)>=(150000 if 'early' in flags else 200000):milestone=str(cal[i].date())
   equities.append((per,name,str(cal[i].date()),eq,expos[-1],len(active),milestone))
  stale=0
  for k,z in active.items():
   p=mark[b-1,k];age=b-1-np.flatnonzero(np.isfinite(cl[:b,k]))[-1];stale+=age>5;ledger.append((per,name,symbols[k],z['strategy'],str(cal[z['entry']].date()),str(cal[b-1].date()),z['price'],p,z['amt'],z['qty']*p-z['amt'],'open mark (unrealised)',z['health']))
  xx=np.array([1e5]+curve);rr=xx[1:]/xx[:-1]-1;years=(cal[b-1]-cal[a]).days/365.25;res=(per,name,len(u),count,len(pnls),len(active),stale,xx[-1]/1e5-1,(xx[-1]/1e5)**(1/years)-1,(xx/np.maximum.accumulate(xx)-1).min(),rr.mean()/rr.std()*np.sqrt(252),np.mean(expos),forced,turn/1e5,np.mean(np.array(pnls)>0),sum(p for p in pnls if p>0)/max(1e-12,-sum(p for p in pnls if p<0)));results.append(res+(milestone,peak_concentration,np.mean(positions),));blocks.extend((per,name,k,v) for k,v in blocked.items());print(per,name,'ret',round(res[7],4),'dd',round(res[9],4),'trades',count,flush=True)
pd.DataFrame(results,columns=['period','policy','candidate_signals','entries','closed','open_end','stale_open','total_return','cagr','max_drawdown','sharpe_zero_rf','mean_exposure','cash_exits','turnover_initial','win_rate_closed','profit_factor_closed','milestone_date','peak_stock_weight','mean_positions']).to_csv(R/'mrams_capital_followup_summary.csv',index=False)
pd.DataFrame(ledger,columns=['period','policy','symbol','strategy','entry_date','exit_or_mark_date','entry_adjusted','exit_or_mark_adjusted','allocation','pnl','reason','health']).to_csv(R/'mrams_capital_followup_trades.csv',index=False)
pd.DataFrame(equities,columns=['period','policy','date','equity','exposure','positions','milestone_date']).to_csv(R/'mrams_capital_followup_equity.csv',index=False)
pd.DataFrame(blocks,columns=['period','policy','reason','count']).to_csv(R/'mrams_capital_followup_blocks.csv',index=False)
