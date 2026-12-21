from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
from mrams_market_health import score_market
R=Path(__file__).resolve().parent
# Manually curated research baskets, NOT official historical constituents. Fixed, retrospective labels.
BASKETS={
'Pharma':'ABBOTINDIA AJANTPHARM AARTIDRUGS ALKEM APLLTD ASTRAZEN AUROPHARMA BIOCON CADILAHC ZYDUSLIFE CIPLA DIVISLAB DRREDDY FDC GLAND GLAXO GLENMARK GRANULES INDOCO IPCALAB JBCHEPHARM JUBLPHARMA LAURUSLABS LUPIN MANKIND MARKSANS MERCK MOREPENLAB NATCOPHARM NEULANDLAB ORCHIDCHEM ORCHPHARMA PANACEABIO PFIZER RANBAXY SANOFI SHASUNPHAR SHILPAMED SMSPHARMA STAR SUNPHARMA TORNTPHARM UNICHEMLAB WOCKPHARMA EMCURE ERIS CAPLIPOINT PIRHEALTH PPLPHARMA',
'Banks':'AXISBANK HDFCBANK ICICIBANK KOTAKBANK SBIN BANKBARODA BANKINDIA CANBK PNB UNIONBANK INDIANB INDUSINDBK FEDERALBNK IDBI IDFCFIRSTB BANDHANBNK AUBANK RBLBANK CUB KARURVYSYA SOUTHBANK YESBANK ALBK ANDHRABANK CORPBANK DENABANK ORIENTBANK SYNDIBANK VIJAYABANK SBBJ UCOBANK IOB CENTRALBK MAHABANK DCB DCBBANK J&KBANK ING VYSYABK INGVYSYABK KTKBANK CSBBANK',
'IT':'TCS INFY WIPRO HCLTECH TECHM MPHASIS PERSISTENT COFORGE NIITTECH LTIM LTI MINDTREE LTTS OFSS TATAELXSI HEXAWARE CYIENT BSOFT KPITTECH MASTEK SONATSOFTW ZENSARTECH ECLERX FSL PATNI POLARIS CMC SATYAMCOMP',
'Auto':'MARUTI TATAMOTORS M&M BAJAJ-AUTO HEROHONDA HEROMOTOCO EICHERMOT TVSMOTOR ASHOKLEY ESCORTS FORCEMOT BALKRISIND MRF APOLLOTYRE CEATLTD JKTYRE BOSCHLTD MOTHERSUMI MOTHERSON BHARATFORG EXIDEIND AMARAJABAT SUNDRMFAST ENDURANCE MINDAIND UNOMINDA',
'Metals':'TATASTEEL JSWSTEEL SAIL HINDALCO HINDZINC VEDL STER NATIONALUM NMDC JINDALSTEL JSL JSLHISAR MOIL HINDCOPPER COALINDIA GPIL RATNAMANI MAHSEAMLES WELCORP',
'Cement':'ULTRACEMCO ACC AMBUJACEM SHREECEM DALBHARAT DALMIABHA RAMCOCEM MADRASCEM JKCEMENT JKLAKSHMI BIRLACORPN INDIACEM HEIDELBERG ORIENTCEM PRISMCEM PRSMJOHNSN STARCEMENT',
'Power':'NTPC POWERGRID TATAPOWER JSWENERGY TORNTPOWER CESC NHPC SJVN NLCINDIA ADANIPOWER GIPCL PTC',
'FMCG':'HINDUNILVR ITC NESTLEIND BRITANNIA DABUR MARICO COLPAL GODREJCP EMAMILTD PGHH GILLETTE TATACONSUM TATAGLOBAL JYOTHYLAB VBL UBL MCDOWELL-N GSKCONS ZYDUSWELL RADICO',
'Capital_goods':'ABB SIEMENS BHEL CGPOWER CROMPGREAV CUMMINSIND THERMAX HONAUT SCHNEIDER POWERINDIA GVT&D GET&D ALSTOMT&D AREVAT&D ELGIEQUIP KIRLOSBROS KIRLOSENG KSB TRITURBINE ELECON AIAENG',
'Oil_gas':'ONGC OIL IOC BPCL HINDPETRO GAIL PETRONET IGL MGL GUJGASLTD GSPL RELIANCE CHENNPETRO MRPL CAIRN ESSAROIL',
'Realty':'DLF GODREJPROP OBEROIRLTY PRESTIGE BRIGADE SOBHA PHOENIXLTD SUNTECK PURVA KOLTEPATIL HDIL OMAXE',
}
z=np.load(R/'mrams_extended_sim_inputs.npz');op,hi,lo,cl,mark,weeki,dates,offset,wi,k,e,av=[z[x] for x in ['op','hi','lo','cl','mark','weeki','dates','offset','wi','k','e','av']];cal=pd.DatetimeIndex(z['cal']);idx=pd.DatetimeIndex(z['idx']);syms=z['symbols'];di=np.repeat(np.arange(len(cal)),np.diff(offset));d=pd.read_csv(R/'mrams_failure_candidate_ledger.csv',parse_dates=['signal_week','entry_session']);assert np.array_equal(d.symbol,syms[k]);assert np.array_equal(d.signal_week.to_numpy(),idx[wi].to_numpy())
m=pd.read_csv(R/'mrams_extended_market_features_reconstructed.csv',index_col=0,parse_dates=True).reindex(idx);s=score_market(m).partial_score.to_numpy()
# Weekly last traded close; do not forward fill absent weeks. No future returns enter scores.
C=pd.DataFrame(cl,index=cal,columns=syms).resample('W-FRI').last().reindex(idx);r=C.pct_change(fill_method=None);r=r.where(r.abs()<=.5);mr=m.proxy.pct_change(13,fill_method=None);d['sector']='unmapped';d['sector_rs13']=np.nan;d['stock_peer_rs13']=np.nan;d['sector_breadth']=np.nan;d['sector_above30']=np.nan;weekly=[];mapping=[]
for sector,names in BASKETS.items():
 names=sorted(set(names.split())&set(syms));mapping.extend([{'symbol':n,'sector':sector} for n in names]);q=r[names];count=q.count(axis=1);total=q.sum(axis=1);rr=(total/count).where(count>=5);index=(1+rr.fillna(0)).cumprod();sec13=index.pct_change(13,fill_method=None).where(rr.notna().rolling(13).sum()==13);rel=(1+sec13)/(1+mr)-1;ma=C[names].rolling(30).mean();valid=ma.notna()&C[names].notna();breadth=((C[names]>ma)&valid).sum(axis=1)/valid.sum(axis=1);breadth=breadth.where(valid.sum(axis=1)>=5);ab=(index>index.rolling(30).mean()).where(rr.notna().rolling(30).sum()==30);weekly.append(pd.DataFrame({'signal_week':idx,'sector':sector,'proxy':index,'return13':sec13,'rs13':rel,'breadth':breadth,'above30':ab,'n':count}));
 for name in names:
  mask=d.symbol.eq(name);ix=pd.DatetimeIndex(d.loc[mask,'signal_week']);peer_count=count-q[name].notna().astype(int);peer_r=((total-q[name].fillna(0))/peer_count).where(peer_count>=5);peer_ix=(1+peer_r.fillna(0)).cumprod();peer13=peer_ix.pct_change(13,fill_method=None).where(peer_r.notna().rolling(13).sum()==13);stock13=C[name].pct_change(13,fill_method=None);stockrel=(1+stock13)/(1+peer13)-1;peer_market=(1+peer13)/(1+mr)-1;d.loc[mask,'sector']=sector;d.loc[mask,'sector_rs13']=peer_market.reindex(ix).to_numpy();d.loc[mask,'stock_peer_rs13']=stockrel.reindex(ix).to_numpy();d.loc[mask,'sector_breadth']=breadth.reindex(ix).to_numpy();d.loc[mask,'sector_above30']=ab.reindex(ix).astype(float).to_numpy()
pd.DataFrame(mapping).to_csv(R/'mrams_sector_proxy_mapping.csv',index=False);pd.concat(weekly).to_csv(R/'mrams_sector_proxy_weekly.csv',index=False);d.to_csv(R/'mrams_sector_candidate_ledger.csv',index=False)
# Diagnostic: compare matched candidates, not unrestricted versus mapped.
valid=d.gate_permitted&d.failure_40d.notna()&d.sector_rs13.notna()&d.stock_peer_rs13.notna();rows=[]
for period,mask in [('all',d.year>=2011),('2011-18',d.year<=2018),('2019-23',d.year.between(2019,2023)),('2024-26',d.year>=2024),('stress',d.signal_week.between('2024-09-30','2026-06-30'))]:
 for name,cond in [('sector_weak',d.sector_rs13<0),('sector_strong',d.sector_rs13>=0),('both_weak',(d.sector_rs13<0)&(d.stock_peer_rs13<0)),('both_strong',(d.sector_rs13>=0)&(d.stock_peer_rs13>=0)),('pharma_weak',(d.sector=='Pharma')&(d.sector_rs13<0)),('pharma_strong',(d.sector=='Pharma')&(d.sector_rs13>=0))]:
  g=d.loc[valid&mask&cond];rows.append(dict(period=period,group=name,n=len(g),fail_pct=g.failure_40d.mean()*100,mean_ret40=g.return_40d.mean()*100,median_ret40=g.return_40d.median()*100))
pd.DataFrame(rows).to_csv(R/'mrams_sector_event_results.csv',index=False)
# Fixed weights; sector bonus only changes priority, not eligibility or exposure. Neutral on unmapped.
source=(R/'mrams_parameter_grid.py').read_text();exec(source[source.index('@njit\ndef sim('):source.index('# Parameter choices.')]);base=np.arange(len(d));mom=pd.Series(d.momentum).groupby(di).rank(pct=True).to_numpy();sec=np.sign(d.sector_rs13.fillna(0).to_numpy());peer=np.sign(d.stock_peer_rs13.fillna(0).to_numpy());results=[];curves=[]
for name,bonus in [('control',np.zeros(len(d))),('sector_only',.15*sec),('sector_and_stock',.10*sec+.10*peer),('weak_market_only',np.where(s[wi]<7,.10*sec+.10*peer,0)),('pharma_only',np.where(d.sector.eq('Pharma'),.10*sec+.10*peer,0))]:
 order=np.lexsort((base,-(mom+bonus),di)) if name!='control' else base
 for period,st,en in [('continuous','2011-01-01','2026-11-30'),('stress_fresh','2024-10-01','2026-06-30')]:
  a=cal.searchsorted(st);b=cal.searchsorted(en,side='right');cv,ex,n,*_=sim(op,hi,lo,cl,mark,weeki,dates,s,offset,wi[order],k[order],e[order],av[order],a,b,False,182,26,.10,3.,.30,5.,2.5,np.array([.25,.5,.75,1.]),.1,.4,int(z['mergeidx']),int(z['mergeday']),.003);eq=pd.Series(cv,index=cal[a:b]);q=np.r_[1e5,cv];yrs=(cal[b-1]-cal[a]).days/365.25;results.append(dict(model=name,period=period,ret=100*(q[-1]/q[0]-1),cagr=100*((q[-1]/q[0])**(1/yrs)-1),dd=100*(q/np.maximum.accumulate(q)-1).min(),entries=n));
  if period=='continuous':
   curves.append(pd.DataFrame({'model':name,'date':eq.index,'equity':eq.values}));
   for tag,st2,en2 in [('stress','2024-10-01','2026-06-30'),('2015-16','2015-01-01','2016-12-31'),('2018-19','2018-01-01','2019-12-31'),('2022','2022-01-01','2022-12-31'),('COVID crash','2020-01-01','2020-03-31'),('COVID recovery','2020-04-01','2020-12-31')]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2011,2027) if y!=2022]:
    prior=eq.loc[eq.index<pd.Timestamp(st2)];qq=np.r_[prior.iloc[-1] if len(prior) else 1e5,eq.loc[st2:en2]];results.append(dict(model=name,period=tag,ret=100*(qq[-1]/qq[0]-1),dd=100*(qq/np.maximum.accumulate(qq)-1).min()))
 print(name,flush=True)
pd.DataFrame(results).to_csv(R/'mrams_sector_proxy_backtests.csv',index=False);pd.concat(curves).to_csv(R/'mrams_sector_proxy_equity.csv.gz',index=False,compression='gzip');print('coverage',len(d),d.sector.ne('unmapped').sum(),valid.sum(),flush=True);print(pd.DataFrame(rows).round(2).to_string(index=False));print(pd.DataFrame(results).query('period in ["continuous","stress","stress_fresh","2015-16","2018-19","2022"]').round(2).to_string(index=False));
# Lupin completed week reference, no use of unfinished Dec4 week for signals.
print('LUPIN weekly',C['LUPIN'].loc[:'2026-11-27'].tail(1), 'ma30',C.LUPIN.rolling(30).mean().loc['2026-11-27'], 'ret13',C.LUPIN.pct_change(13,fill_method=None).loc['2026-11-27'], 'ret26',C.LUPIN.pct_change(26,fill_method=None).loc['2026-11-27']);print(d.loc[d.symbol.eq('LUPIN'),['signal_week','engine','score','sector_rs13','stock_peer_rs13']].tail(8).to_string(index=False))
