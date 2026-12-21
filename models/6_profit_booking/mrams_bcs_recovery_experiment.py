from pathlib import Path
R=Path(__file__).resolve().parent
import zipfile
with zipfile.ZipFile(R/'MRAMS_capital_allocation_research.zip') as z:
 source=z.read('mrams_capital_followup.py').decode().split('configs=')[0]
exec(source)
# Exhaustion scoring on completed weekly data. Extension/acceleration use recent 4-week history.
ex=(dist.rolling(4,min_periods=1).max()>.40)
ac=((C/C.shift(3)-1).rolling(4,min_periods=1).max()>.25)
wide=(H-L)>(2*atr.shift(1)); vol=V>2*V.shift(1).rolling(13).mean()
wick=(H-np.maximum(O,C))/(H-L).replace(0,np.nan)
weak=clv<=.35; reject=((wick>=.40)&weak)|((O/C.shift(1)-1>=.03)&(C<O)&weak)
rsweak=(RS<RS.shift(4)); breakdown=(C<ma10)&(C<L.shift(1).rolling(4).min())
bcs=(2*ex.astype(float)+2*ac.astype(float)+.75*wide+.75*vol+2*reject+1*rsweak+1.5*breakdown).where(C.notna())
sc=bcs[symbols].to_numpy();rejection=(reject|breakdown)[symbols].to_numpy()
# Freeze target and gate. Compare independent overlays. Same full-period date conventions as earlier.
policies=['T1 + T2 + runner','T1 + BCS + T2 + runner','T1 + BCS + T2 + extended runner']
periods={'2019-23':('2019-03-01','2023-06-30','2023-12-29'),'2024-25':('2024-01-01','2025-06-27','2025-12-31'),'continuous':('2019-03-01','2025-06-27','2025-12-31')}
results=[]; ledger=[];equities=[]
for per,(start,cut,end) in periods.items():
 a,b=cal.searchsorted(pd.Timestamp(start)),cal.searchsorted(pd.Timestamp(end),side='right');u=sig[sig.week.between(start,cut)];groups={i:list(g.itertuples()) for i,g in u.groupby('di')}
 for allocation in ['original','40% growth']:
  for mode in policies:
   cash=1e5;active={};last={};curve=[];pnls=[];milestone=False;entries=partials=recovered=forced=0;expos=[];closed=0
   def sell(k,p,reason,q=None):
    global cash,partials,recovered,forced,closed
    z=active[k];q=z['qty'] if q is None else min(z['qty'],q)
    if q<=1e-10:return
    basis=q*z['price'];net=q*p-.003*basis;cash+=net;z['proceeds']+=net;z['qty']-=q;z['pnl']+=net-basis
    isfull=z['qty']<=1e-8;forced+=reason=='cash call'
    if not isfull:partials+=1
    if z['proceeds']>=z['amt']-1e-7 and not z['recovered'] and not isfull:z['recovered']=True;recovered+=1
    ledger.append((per,allocation,mode,symbols[k],z['strategy'],str(cal[z['entry']].date()),str(cal[i].date()),z['price'],p,q,net,net-basis,reason,z['proceeds'],z['amt'],z['qty'],z['recovered']))
    if isfull:closed+=1;pnls.append(z['pnl']);active.pop(k)
   def partial(k,p,reason,q):
    z=active[k];need=max(0,z['amt']-z['proceeds']);net_per=p-.003*z['price'];
    if need<=1e-7 or net_per<=0 or p<=z['price']:return
    sell(k,p,reason,min(q,need/net_per))
   for i in range(a,b):
    wi=weeki[i];s=score[wi] if wi>=0 else np.nan;cap=0 if not np.isfinite(s) or s<5 else .25 if s<6 else .5 if s<7 else .75 if s<8 else 1.;cc=np.isfinite(s) and s<2.5
    diversified=allocation=='original' or milestone
    for k,z in list(active.items()):
     if cc:z['pending']='cash call'
     if symbols[k]=='TATACOFFEE' and cal[i]>=pd.Timestamp('2023-12-29'):z['pending']='announced corporate action'
     o=op[i,k]
     if not np.isfinite(o):continue
     if z['pending']:sell(k,o,z['pending']);continue
     if not (z['recovered'] or ('extended' in mode and z['t1'])) and cal[i]>=cal[z['entry']]+pd.Timedelta(days=182):sell(k,o,'time');continue
     if o<=z['stop']:sell(k,o,'stop gap');continue
     if mode=='baseline' and o>=z['target']:sell(k,o,'target gap');continue
     if mode!='baseline' and not z['t1'] and o>=z['price']*1.30:
      z['t1']=True;partial(k,o,'T1 gap',z['initial_qty']/3)
     if k not in active:continue
     if z['t1'] and not z['recovered'] and o>=z['price']*1.70:partial(k,o,'T2 gap',z['qty'])
     if k not in active:continue
     if 'BCS' in mode and z['t1'] and not z['recovered'] and wi>=0 and wi>z['last_bcs']:
      z['last_bcs']=wi;v=sc[wi,k]
      if rejection[wi,k] and np.isfinite(v):
       if v>=7.5 and z['tier']<2:z['tier']=2;partial(k,o,'BCS 7.5',z['qty']*.5)
       elif v>=6 and z['tier']<1:z['tier']=1;partial(k,o,'BCS 6',z['qty']*.25)
     # Separate runner test: after recovering principal, trail by 20% of peak; never loosen prior stop.
    def value(k,z):
     p=op[i,k] if np.isfinite(op[i,k]) else mark[i-1,k] if i else z['price'];return z['qty']*(p if np.isfinite(p) else z['price'])
    exposure=sum(value(k,z) for k,z in active.items());equity=cash+exposure
    for r in sorted(groups.get(i,[]),key=lambda r:(-r.rank,r.symbol)):
     k=r.k;o=op[i,k]
     if cap<=0 or (r.symbol=='TATACOFFEE' and cal[i]>=pd.Timestamp('2023-12-29')):continue
     maxpos=10 if diversified else 2
     if k in active or len(active)>=maxpos or r.wi-last.get(k,-999)<26 or not np.isfinite(o):continue
     stop=max(.01*o,o-max(3*r.atr,.03*o) if r.strategy==keys[0] else o*.90);target=o*1.30 if r.strategy==keys[1] else np.inf
     amt=min((.1 if diversified else .4)*equity,cash/1.003,max(0,cap*equity-exposure))
     if amt<1000:continue
     cash-=amt;exposure+=amt;entries+=1;last[k]=r.wi;active[k]={'qty':amt/o,'initial_qty':amt/o,'price':o,'amt':amt,'entry':i,'strategy':r.strategy,'stop':stop,'target':target,'peak':o,'atr':r.atr,'pending':None,'proceeds':0.,'pnl':0.,'t1':False,'tier':0,'last_bcs':r.wi,'recovered':False}
    for k,z in list(active.items()):
     o,h,l,c=[p[i,k] for p in pan]
     if not np.isfinite(c):continue
     if l<=z['stop']:sell(k,min(o,z['stop']),'stop');continue
     if mode=='baseline' and h>=z['target']:sell(k,max(o,z['target']),'target');continue
     if mode!='baseline' and not z['t1'] and h>=z['price']*1.30:
      z['t1']=True;partial(k,max(o,z['price']*1.30),'T1',z['initial_qty']/3)
     if k not in active:continue
     if z['t1'] and not z['recovered'] and h>=z['price']*1.70:partial(k,max(o,z['price']*1.70),'T2',z['qty'])
     if k not in active:continue
     z['peak']=max(z['peak'],h)
     if z['strategy']==keys[0]:z['stop']=max(z['stop'],z['peak']-3*z['atr'])
     if z['recovered'] or ('extended' in mode and z['t1']):z['stop']=max(z['stop'],.8*z['peak'])
    val=sum(z['qty']*mark[i,k] for k,z in active.items());eq=cash+val;curve.append(eq);expos.append(val/eq)
    if eq>=200000:milestone=True
    equities.append((per,allocation,mode,str(cal[i].date()),eq,expos[-1]))
   xx=np.array([1e5]+curve);rr=xx[1:]/xx[:-1]-1;years=(cal[b-1]-cal[a]).days/365.25
   results.append((per,allocation,mode,xx[-1],(xx[-1]/1e5)**(1/years)-1,(xx/np.maximum.accumulate(xx)-1).min(),rr.mean()/rr.std()*np.sqrt(252),entries,closed,partials,recovered,forced,len(active),np.mean(expos)))
   print(results[-1],flush=True)
pd.DataFrame(results,columns=['period','allocation','policy','final_equity','cagr','max_drawdown','sharpe_zero_rf','entries','closed','partial_sales','principal_recovered_positions','cash_calls','open_end','mean_exposure']).to_csv(R/'mrams_bcs_recovery_summary.csv',index=False)
pd.DataFrame(ledger,columns=['period','allocation','policy','symbol','engine','entry_date','sale_date','entry_price_adjusted','sale_price_adjusted','quantity_adjusted','net_sale_proceeds','realised_pnl','reason','cumulative_net_proceeds','initial_allocation','remaining_quantity','recovered']).to_csv(R/'mrams_bcs_recovery_sales.csv',index=False)
pd.DataFrame(equities,columns=['period','allocation','policy','date','equity','exposure']).to_csv(R/'mrams_bcs_recovery_equity.csv',index=False)
