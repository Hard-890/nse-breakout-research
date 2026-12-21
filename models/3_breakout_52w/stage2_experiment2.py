from pqread import read
import numpy as np,pandas as pd,glob,os
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,brier_score_loss
cols='date symbol series isin open high low close volume turnover adj_factor_cumulative adj_close'.split(); weekly=[]; audit=[]; daily=[]
for path in sorted(glob.glob('/mnt/data/nse_20*.parquet')):
 d=read(path,cols);n=len(d);d['date']=pd.to_datetime(d.date,unit='D');d['week']=d.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
 good=(d.series=='EQ') & d['isin'].str.startswith('INE',na=False) & (d[['open','high','low','close','adj_factor_cumulative']]>0).all(axis=1) & (d.high>=d[['open','close','low']].max(axis=1)) & (d.low<=d[['open','close']].min(axis=1)) & (d.volume>0)&(d.turnover>0)
 d=d[good].sort_values(['symbol','date']);dup=d.duplicated(['symbol','date']).sum();d=d.drop_duplicates(['symbol','date']);err=(d.close*d.adj_factor_cumulative-d.adj_close).abs().max();audit.append([os.path.basename(path),n,len(d),int(dup),str(d.date.min().date()),str(d.date.max().date()),float(err)])
 d['rawclose']=d.close; d['volume']=d.volume/d.adj_factor_cumulative
 for c in ['open','high','low','close']:d[c]*=d.adj_factor_cumulative
 daily.append(d[['date','symbol','open','high','low','close']].copy()); weekly.append(d.groupby(['symbol','week'],sort=False).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),rawclose=('rawclose','last'),volume=('volume','sum'),turnover=('turnover','sum'),days=('date','size')).reset_index());print('decoded',audit[-1],flush=True)
w=pd.concat(weekly).sort_values(['symbol','week']).groupby(['symbol','week'],sort=False).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),rawclose=('rawclose','last'),volume=('volume','sum'),turnover=('turnover','sum'),days=('days','sum')).reset_index();w['dailyturn']=w.turnover/w.days
idx=pd.date_range(w.week.min(),w.week.max(),freq='W-FRI');O,H,L,C,RAW,V,T,D=[w.pivot(index='week',columns='symbol',values=k).reindex(idx) for k in ['open','high','low','close','rawclose','volume','dailyturn','days']]
liquid=(T.rolling(10).mean()>=5e7)&(RAW>=50)&(D>=2)
ret=C/C.shift(1)-1;B=(1+ret.where(liquid.shift(1,fill_value=False)&ret.abs().le(.5)).mean(axis=1).fillna(0)).cumprod();RS=C.div(B,axis=0);MRS=RS/RS.rolling(52).mean()-1
ma=C.rolling(30).mean();ma10=C.rolling(10).mean();slope=ma/ma.shift(4)-1;accel=slope-slope.shift(4);dist=C/ma-1
rv=V/V.shift(1).rolling(4).mean();tr=np.maximum(H-L,np.maximum((H-C.shift()).abs(),(L-C.shift()).abs()))/C.shift();vc=tr.shift(1).rolling(4).mean()/tr.shift(1).rolling(13).mean();e13=RS/RS.shift(13)-1;e26=RS/RS.shift(26)-1;rsh=RS/RS.rolling(26).max();near52=C/H.rolling(52).max();clv=(C-L)/(H-L).replace(0,np.nan)
trend=(C>ma)&(slope>0);emerging=(C>ma)&(slope>=-.01)&(accel>0);prevweak=(C.shift(1)<=ma.shift(1)*1.05).rolling(12).sum()>=3
br=pd.DataFrame(False,index=C.index,columns=C.columns);pre=br.copy();piv=ma*np.nan;bp=piv.copy();depth=piv.copy();dur=piv.copy()
for n in [12,20,32,52]:
 hi=H.shift().rolling(n).max();lo=L.shift().rolling(n).min();dep=1-lo/hi;base=(dep<=.35)&(dep>=.06);b=base&(C>hi)&(C.shift()<=hi)&(C/hi<=1.07);p=base&(C<=hi)&(C/hi>=.90)
 br|=b;pre|=p;bp=bp.mask(b,hi);sel=b|p;piv=piv.mask(sel,hi);depth=depth.mask(sel,dep);dur=dur.mask(sel,n)
first=br&(rv>=1.3)&(C>ma)&(slope>=-.01);classic=br&False;stack=classic.copy();tight=classic.copy()
for n in range(3,25):
 hi=H.shift().rolling(n).max();lo=L.shift().rolling(n).min();fp=bp.shift(n+1);adv=hi/fp-1;dep=1-lo/hi;g=first.shift(n+1,fill_value=False)&(adv>0)&(adv<=.45)&(lo>=fp*.97)&(C>hi)&(C.shift()<=hi)&(C/hi<=1.05)
 if n>=5:classic|=g&(adv<.20)&(dep<=.15);stack|=g&(adv>=.20)&(dep<=.15)
 if n<=4:tight|=g&(dep<=.10)
valid=liquid&MRS.notna()&e26.notna()&vc.notna();confirm=(rv>=1.5)&(MRS>0)&(MRS>MRS.shift(4))&(clv>=.65)&(dist<=.25)
strategies={'30W trend entry':valid&trend&~trend.shift(1,fill_value=False),'12W raw breakout':valid&(C>H.shift().rolling(12).max())&(C.shift()<=H.shift().rolling(12).max()),'Weinstein proxy':valid&br&trend&(rv>=2)&(MRS>0)&(dist<=.25),'V2 classic proxy':valid&classic&trend&(ma10>ma)&confirm,'V3 multi-base proxy':valid&(br|classic|stack|tight)&trend&confirm,'V4 early watch':valid&pre&emerging&prevweak&(rsh>=.95)&(e13>0)&(vc<=.85)&(dist<=.20),'V4 early breakout':valid&br&(trend|emerging)&prevweak&(rsh>=.95)&(e13>0)&(vc<=.85)&(rv>=1.3)&(clv>=.6)&(dist<=.25)}
# Extra entry engines and breadth filter
from numba import njit
high12=H.shift().rolling(12).max();high52=H.shift().rolling(52).max();ath=H.expanding(min_periods=104).max().shift();r4=1-L.shift().rolling(4).min()/H.shift().rolling(4).max();r12=1-L.shift().rolling(12).min()/high12
vcp=valid&trend&(C>high12)&(r4<=.1)&(r4<r4.shift(4)*.8)&(r12<=.35)&(vc<=.85)&(dist<=.25)
retest=valid&False
for n in range(1,9):
 p=bp.shift(n);g=first.shift(n,fill_value=False)&(L<=p*1.04)&(L>=p*.93)&(C>=p)&(C<=p*1.1)&(C>C.shift())&(rv<=1.3)
 for k in range(1,n):g&=C.shift(k)>=p*.97
 retest|=g
mom=((C/C.shift(26)-1)/ret.rolling(26).std()+(C/C.shift(52)-1)/ret.rolling(52).std())/2;rank=mom.where(liquid).rank(axis=1,pct=True)
strategies.update({'52W high':valid&trend&(C>high52)&(dist<=.3),'Observed-history high':valid&trend&(C>ath)&(dist<=.3),'VCP proxy':vcp,'First retest proxy':valid&trend&retest&(MRS>0),'Tight continuation':valid&tight&trend&confirm,'Momentum top decile':valid&trend&(rank>=.9),'Momentum + VCP':vcp&(rank>=.8),'Momentum + retest':valid&trend&retest&(rank>=.8)})
breadth=((C>ma)&liquid).sum(axis=1)/liquid.sum(axis=1);gate=(breadth>=.5)&((breadth>=.65)|(breadth>breadth.shift(4)))
# Daily execution with actual next-session open and gap-aware stops; weekly SMA exits execute next open.
d=pd.concat(daily,ignore_index=True).sort_values(['symbol','date']).reset_index(drop=True);del daily;d['week']=d.date.dt.to_period('W-FRI').dt.end_time.dt.normalize();d['pos']=np.arange(len(d));positions=d.groupby(['symbol','week']).pos.last().unstack('symbol').reindex(index=C.index,columns=C.columns);pi=positions.to_numpy();ok=np.isfinite(pi);m10=np.full(len(d),np.nan);m30=m10.copy();m10[pi[ok].astype(int)]=ma10.to_numpy()[ok];m30[pi[ok].astype(int)]=ma.to_numpy()[ok];atr=(tr*C.shift()).rolling(13).mean();ids=pd.factorize(d.symbol)[0].astype(np.int32);dates=d.date.to_numpy(dtype='datetime64[D]').astype(np.int64);o,h,l,c=[d[k].to_numpy(float) for k in ['open','high','low','close']];marketdays=np.unique(dates);nd=np.searchsorted(marketdays,dates,side='right');nd=np.where(nd<len(marketdays),marketdays[np.minimum(nd,len(marketdays)-1)],-1)
@njit
def sim(s,av,mode,limit):
 j=s+1
 if j>=len(o) or ids[j]!=ids[s] or dates[j]!=nd[s] or dates[j]>limit:return -1,np.nan,0
 en=o[j];stop=en*(.93 if mode in (0,5) else .90);target=en*(1.15 if mode in (0,5) else 1.30 if mode==1 else 1e9)
 if mode==2:stop=en-max(3*av,.03*en)
 peak=en;expiry=dates[j]+(84 if mode==0 else 182);pending=False
 for k in range(j,len(o)):
  if ids[k]!=ids[s] or dates[k]>limit:return -1,np.nan,0
  if k>j and dates[k]!=nd[k-1]:return -1,np.nan,0
  if pending or dates[k]>=expiry:return k,o[k]/en-1-.003,2
  if o[k]<=stop:return k,o[k]/en-1-.003,0
  if o[k]>=target:return k,o[k]/en-1-.003,1
  if l[k]<=stop:return k,stop/en-1-.003,0
  if h[k]>=target:return k,target/en-1-.003,1
  if mode==2:
   peak=max(peak,h[k]);stop=max(stop,peak-3*av)
  if mode==3 and np.isfinite(m10[k]) and c[k]<m10[k]:pending=True
  if mode==4 and np.isfinite(m30[k]) and c[k]<m30[k]:pending=True
 return -1,np.nan,0
periods={'development':('2019-03-01','2023-06-30','2023-12-29'),'revisited':('2024-01-01','2025-06-27','2025-12-31')};modes=['7/15 12w','10/30 26w','3 weekly ATR trail 26w','10W SMA + 10% stop 26w','30W SMA + 10% stop 26w','7/15 26w','10% stop no target 26w'];results=[];trades=[]
for name,mask in strategies.items():
 for filt in ['none','breadth']:
  mask2=mask if filt=='none' else mask.mul(gate,axis=0).astype(bool)
  for per,(a,b,end) in periods.items():
   sub=mask2.loc[a:b];rr,cc=np.where(sub.to_numpy());last={};sels=[];limit=int(np.datetime64(end,'D').astype(int));offset=idx.get_loc(sub.index[0]);
   for r,col in zip(rr,cc):
    ri=r+offset
    if ri-last.get(col,-999)<26:continue
    ss=pi[ri,col];av=atr.iat[ri,col]
    if not np.isfinite(ss) or not np.isfinite(av):continue
    ss=int(ss);sigday=int(idx[ri].to_datetime64().astype('datetime64[D]').astype(int));lastmarket=marketdays[np.searchsorted(marketdays,sigday,side='right')-1]
    if dates[ss]!=lastmarket:continue
    last[col]=ri;sels.append((ss,av,ri,col))
   for mode,exitname in enumerate(modes):
    vals=[];miss=0
    for ss,av,ri,col in sels:
     k,v,why=sim(ss,av,mode,limit)
     if not np.isfinite(v):miss+=1;continue
     vals.append(v);trades.append((name,filt,per,exitname,str(idx[ri].date()),d.symbol.iat[ss],int(dates[ss+1]),int(dates[k]),v,why,float(rank.iat[ri,col]),float(breadth.iat[ri])))
    v=np.array(vals);results.append((name,filt,per,exitname,len(sels),len(v),miss,np.mean(v) if len(v) else np.nan,np.median(v) if len(v) else np.nan,np.mean(v>0) if len(v) else np.nan,v[v>0].sum()/max(1e-12,-v[v<0].sum()) if len(v) else np.nan))
 print('tested',name,flush=True)
summary=pd.DataFrame(results,columns=['strategy','filter','period','exit','signals','trades','missing','mean_net','median_net','win_rate','profit_factor']);summary.to_csv('/mnt/data/stage2_exp2_summary.csv',index=False);td=pd.DataFrame(trades,columns=['strategy','filter','period','exit','signal_week','symbol','entry_day','exit_day','net','reason','momentum_rank','breadth']);td.to_csv('/mnt/data/stage2_exp2_trades.csv.gz',index=False,compression='gzip');breadth.rename('breadth').to_csv('/mnt/data/stage2_exp2_breadth.csv');print(summary[(summary.period=='revisited')&(summary['filter']=='none')].pivot(index='strategy',columns='exit',values='mean_net').round(4).to_string(),flush=True)
