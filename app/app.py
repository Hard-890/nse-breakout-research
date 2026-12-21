import os,json,io
from datetime import datetime,date,timedelta,time
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
import streamlit as st
from engine import clean, demo, gate, symbols
from market import demo_universe, split_universe
from daily import DEFAULT,DATA,ROOT,Live,membership,download_membership,pipeline,fundamental_status,ai_report,save_run,run_history
from validation import replay,profile,outcome
st.set_page_config(page_title='ABMS | Daily opportunities',layout='wide')
st.title('ABMS — Daily opportunities')
st.caption('Consolidated research release 1.0 • Private local application • No order execution')
st.warning('Research candidate ≠ buy signal. MRAMS inputs and sector scores are experimental proxies; original frozen backtest not reproduced. Live connectors require your credentials and verification.')
now=datetime.now(ZoneInfo('Asia/Kolkata')); latest=now.date() if now.time()>=time(16,0) else now.date()-timedelta(days=1)
while latest.weekday()>4: latest-=timedelta(days=1)
userfile=DATA/'user_settings.json'; cfg=DEFAULT.copy()
if userfile.exists():
    try: cfg.update({k:v for k,v in json.loads(userfile.read_text()).items() if k in DEFAULT})
    except Exception: st.warning('Invalid saved settings; defaults restored')
with st.sidebar:
    st.header('Settings')
    cfg['max_pivot_extension_pct']=st.number_input('Max pivot extension %',1.,15.,float(cfg['max_pivot_extension_pct']),.5)
    cfg['max_ma_extension_pct']=st.number_input('Max 30-week MA extension %',5.,30.,float(cfg['max_ma_extension_pct']),1.)
    cfg['min_price']=st.number_input('Minimum price ₹',50.,10000.,float(cfg['min_price']))
    cfg['min_turnover_cr']=st.number_input('Minimum turnover ₹ crore',5.,100.,float(cfg['min_turnover_cr']))
    cfg['fundamental_limit']=st.number_input('Max fundamental reviews',1,30,int(cfg['fundamental_limit']))
    cfg['ai_limit']=st.number_input('Max AI-reviewed stocks',1,5,int(cfg['ai_limit']))
    cfg['initial_capital']=st.number_input('Paper starting capital ₹',10000,10000000,int(cfg['initial_capital']),10000)
    cfg['position_pct']=st.number_input('Paper initial position %',1.,40.,float(cfg['position_pct']))
    cfg['stop_pct']=st.number_input('Hypothetical stop %',2.,20.,float(cfg['stop_pct']))
    cfg['target_pct']=st.number_input('Hypothetical target %',10.,50.,float(cfg['target_pct']))
    cfg['max_sessions']=st.number_input('Shadow trade session limit',20,260,int(cfg['max_sessions']))
    cfg['round_trip_cost_pct']=st.number_input('Assumed round-trip costs %',0.,3.,float(cfg['round_trip_cost_pct']),.05)
    cfg['ai_model']=st.text_input('OpenAI API model',cfg['ai_model'])
    if st.button('Save settings'): userfile.write_text(json.dumps(cfg,indent=2)); st.success('Saved locally. No reinstall needed.')
    st.caption('Settings tighten the inherited scanner; looser limits do not override its fixed safety checks.')
scan,history,validate=st.tabs(['Daily scan','Research history & paper tracking','Historical validation'])
with scan:
    mode=st.radio('Data source',['Synthetic demo','Live: Nifty 500 / Upstox','Upload broad-universe CSV'],horizontal=True)
    asof=st.date_input('End-of-day cutoff (IST)',date(2026,12,11) if mode=='Synthetic demo' else latest,max_value=max(latest,date(2026,12,11)),key='asof'+mode)
    token=''; memfile=ohlcv=None; allowed=False
    if mode=='Live: Nifty 500 / Upstox':
        token=st.text_input('Upstox Analytics Token',os.getenv('UPSTOX_ACCESS_TOKEN',''),type='password'); memfile=st.file_uploader('Optional official constituent CSV override (symbol, sector/Industry, ISIN)',type='csv')
        allowed=st.checkbox('I may use these data privately and have checked price adjustments and membership limitations.')
        st.caption('Live mode uses current membership only. Industry labels are a sector proxy. It does not reconstruct historical index membership.')
    elif mode=='Upload broad-universe CSV':
        ohlcv=st.file_uploader('symbol, sector, date, open, high, low, close, volume',type='csv'); allowed=st.checkbox('I verified date-specific universe, data rights and corporate-action adjustments.')
    with st.expander('Optional scanner shortlist (default: scan all members)'):
        sl=st.text_area('Stock symbols'); sf=st.file_uploader('Chartink CSV (symbol/nsecode)',type='csv',key='scanner')
        jf=st.file_uploader('Chartink webhook JSON export (stocks field)',type='json')
        use_alerts=st.checkbox('Use same-day alerts from optional local Chartink receiver',disabled=mode=='Synthetic demo')
    ai_on=st.checkbox('Optional web-researched AI report (paid API call; sends shortlisted metrics to OpenAI)',disabled=mode=='Synthetic demo')
    key=st.text_input('OpenAI API key',os.getenv('OPENAI_API_KEY',''),type='password') if ai_on else ''
    if st.button('Run daily scan',type='primary'):
        st.session_state.pop('result',None); st.session_state.pop('replay',None); st.session_state.pop('portfolio_result',None); client=None
        try:
            if mode!='Synthetic demo' and (asof!=latest if mode.startswith('Live') else asof>latest): raise ValueError('Live scan requires current completed cutoff; historical data use CSV mode')
            if mode!='Synthetic demo' and not allowed: raise ValueError('Confirm data provenance first')
            progress=st.progress(0,text='Collecting data'); issues={}; ids={}
            if mode=='Synthetic demo':
                frames,mapping=demo_universe(asof); demos=demo(asof); short=list(demos); # market universe stays independent of scanner
                rows,market,sectors=pipeline(frames,mapping,asof,cfg,shortlist=[])
                from daily import scan_stock
                from market import apply_context
                mm=dict(zip(short,['Demo sector 4','Demo sector 3','Demo sector 4','Demo sector 1'])); rows=apply_context([scan_stock(f,asof,s,cfg) for s,f in demos.items()],market,sectors,mm); frames.update(demos); mapping.update(mm); market['source']='Synthetic experimental proxy'
            else:
                if mode.startswith('Live'):
                    client=Live(token); m=membership(pd.read_csv(memfile,dtype=str)) if memfile else download_membership(); mapping=dict(zip(m.symbol,m.sector)); ids=dict(zip(m.symbol,m['isin'])); frames={}
                    for j,(sym,isin) in enumerate(ids.items()):
                        try: frames[sym]=client.fetch(sym,isin,asof)
                        except Exception as e:
                            issues[sym]=str(e) if isinstance(e,ValueError) else type(e).__name__; frames[sym]=pd.DataFrame()
                            if 'HTTP 401' in issues[sym] or 'HTTP 403' in issues[sym]: raise ValueError('Upstox authentication/permission failed; check token')
                        progress.progress((j+1)/len(ids),text=f'Fetching {j+1}/{len(ids)} • {sym}')
                else:
                    if not ohlcv: raise ValueError('Upload broad-universe CSV')
                    frames,mapping=split_universe(pd.read_csv(ohlcv))
                raw=sl
                if sf:
                    f=pd.read_csv(sf,dtype=str); f.columns=f.columns.str.strip().str.lower(); col=next((x for x in ['symbol','nsecode','nse code','stock symbol'] if x in f),None)
                    if not col: raise ValueError('Scanner CSV missing symbol column')
                    raw+='\n'+'\n'.join(f[col].dropna())
                if jf:
                    from webhook import parse_payload
                    raw+='\n'+'\n'.join(parse_payload(json.load(jf)))
                if use_alerts:
                    from webhook import alerts_on
                    received=alerts_on(asof)
                    if not received and not raw.strip(): raise ValueError('No received alerts for this date; disable alert filtering to scan all members')
                    raw+='\n'+'\n'.join(received)
                short=symbols(raw) if raw.strip() else None
                rows,market,sectors=pipeline(frames,mapping,asof,cfg,short,lambda i,n:progress.progress(i/max(n,1),text=f'Assessing {i}/{n}'))
            for a in rows: a['fundamental_status']='Not reviewed'; a['historical_status']='Not reviewed'
            candidates=[a for a in rows if a['status'].endswith('— research')]
            for a in candidates[:cfg['fundamental_limit']]:
                sym=a['symbol']; progress.progress(0,text=f'Researching {sym}')
                if client:
                    try:
                        f=client.fundamentals(ids.get(sym,'')); a.update(f); a['fundamental_status']=fundamental_status(f,a['sector'])
                    except Exception as e: a['fundamental_status']='Unavailable: '+(str(e) if isinstance(e,ValueError) else type(e).__name__)
                try: a.update(profile(frames[sym],asof,cfg)); a['historical_status']='Experimental prior episodes'
                except Exception: a['historical_status']='Unavailable'
                if a['fundamental_status']=='Growth checks failed': a['research_status']='Fundamental caution — review'
            # No invented 100-point combined score. Prioritise reviewed candidates with growth check passed, without overriding gates.
            order={a['symbol']:i for i,a in enumerate(rows)}
            rows.sort(key=lambda a:(0 if a['research_status'].endswith('— research') else 1,0 if a['fundamental_status']=='Growth checks passed (partial)' else 1,order[a['symbol']]))
            report=None
            if ai_on and mode!='Synthetic demo':
                shortlist=[a for a in rows if a['research_status'].endswith('— research')][:cfg['ai_limit']]
                if shortlist:
                    try: report=ai_report(key,cfg['ai_model'],shortlist,asof)
                    except Exception as e: st.warning('AI unavailable: '+(str(e) if isinstance(e,ValueError) else type(e).__name__))
            for a in rows: a['run_date']=str(asof); a['data_source']=mode
            progress.empty(); save_run(asof,mode,rows,market,sectors,cfg)
            st.session_state['result']=(rows,market,sectors,frames,asof,mode,report,cfg.copy(),issues)
            st.session_state['mapping']=mapping
        except Exception as e: st.error(str(e) if isinstance(e,ValueError) else type(e).__name__+': '+str(e)[:250])
        finally:
            if client: client.close()
    if 'result' in st.session_state:
        rows,market,sectors,frames,rd,source,report,run_cfg,issues=st.session_state.result; df=pd.DataFrame(rows); g,cap=gate(market.get('S'),market.get('R'))
        st.subheader(f'{rd} | {source}')
        if source=='Synthetic demo': st.info('Artificial demonstration only.')
        a,b,c,d=st.columns(4); a.metric('MRAMS S',f"{market['S']:.2f}" if market.get('S') is not None else 'Unavailable'); b.metric('Protection R',f"{market['R']:.2f}" if market.get('R') is not None else 'Unavailable'); c.metric('Exposure ceiling',f'{cap}%'); d.metric('Scanned',len(df)); st.write(g.replace('Manual gate','Market gate'))
        if market.get('error'): st.warning(market['error'])
        if issues: st.warning(f'{len(issues)} failed history requests. No stale substitution.'); st.expander('Data errors').write(issues)
        st.dataframe(sectors.round(2),hide_index=True,use_container_width=True)
        if not df.empty:
            candidates=df[df.research_status.str.endswith('— research')]; st.subheader('Research candidates'); st.caption('Ranking: setup status, partial fundamental review, sector proxy and momentum. No probability or return promise.')
            if candidates.empty: st.info('No qualifying research candidate at this cutoff.')
            cols=[c for c in ['symbol','research_status','sector','sector_proxy_score','close','entry_pivot','entry_extension_pct','entry_ceiling','fundamental_status','completed_episodes'] if c in df]
            st.dataframe(candidates[cols].round(2),hide_index=True,use_container_width=True)
            with st.expander('All stocks, watchlist and rejection reasons'): st.dataframe(df[cols].round(2),hide_index=True,use_container_width=True)
            st.download_button('Export all assessments',df.to_csv(index=False),'abms_assessment.csv')
            chosen=st.selectbox('Inspect stock',df.symbol.tolist()); st.write(df[df.symbol==chosen].iloc[0].dropna().to_dict())
            if chosen in frames:
                try: st.line_chart(clean(frames[chosen],rd).close.tail(250))
                except ValueError: pass
        if report:
            st.subheader('AI research — verify independently'); st.write(report[0]); st.write(report[1])
        with st.expander('Market calculation evidence'): st.write(market)
with history:
    h=run_history(); st.caption('Runs stored locally, credentials never saved. Paper tracking uses stored candidate lists and subsequent candles; not actual orders.')
    if h.empty: st.info('Run a scan to populate history.')
    else:
        st.dataframe(h[['id','asof','source']],hide_index=True); rid=st.selectbox('Saved run ID',h.id.tolist()); saved=h[h.id==rid].iloc[0]; old=pd.DataFrame(json.loads(saved['rows'])); st.dataframe(old,hide_index=True)
        if 'result' in st.session_state and st.button('Evaluate saved candidates using current loaded candles'):
            _,_,_,frames,rd,source,_,run_cfg,_=st.session_state.result
            if source=='Synthetic demo' or source!=saved['source'] or pd.Timestamp(rd)<pd.Timestamp(saved['asof']): st.error('Load matching non-synthetic data with a later cutoff. Synthetic runs regenerate artificial price paths.')
            else:
                tracked=[]
                for a in old.to_dict('records'):
                    if str(a.get('research_status','')).endswith('— research') and a['symbol'] in frames:
                        try: tracked.append({'symbol':a['symbol'],**outcome(frames[a['symbol']],saved['asof'],rd,json.loads(saved['config']) if saved['config'] else run_cfg)})
                        except ValueError: pass
                st.dataframe(pd.DataFrame(tracked)); st.caption('Shadow outcomes use settings saved with the original run (or current settings for older runs); not actual fills or portfolio-level results.')
with validate:
    st.warning('Experimental non-overlapping single-stock setup replay. No MRAMS/sector gates, fundamental point-in-time data, AI, portfolio constraints or survivorship adjustment. Not a combined backtest or CAGR.')
    if 'result' in st.session_state:
        _,_,_,frames,rd,source,_,run_cfg,_=st.session_state.result
        start=st.date_input('Replay start',rd-timedelta(days=365),max_value=rd); selection=st.multiselect('Symbols to replay (choose up to 20)',list(frames),default=list(frames)[:min(4,len(frames))])
        if st.button('Run historical setup replay'):
            if len(selection)>20: st.error('Choose at most 20 symbols per replay.')
            else:
                p=st.progress(0); res=replay({s:frames[s] for s in selection},start,rd,run_cfg,lambda i,n:p.progress(i/max(n,1))); p.empty(); st.session_state['replay']=res
        if 'replay' in st.session_state:
            res=st.session_state.replay; st.dataframe(res); st.download_button('Export replay',res.to_csv(index=False),'abms_replay.csv')
    else: st.info('Load data via Daily scan first.')
        
with validate:
    st.divider(); st.subheader('Market + sector + technical portfolio replay')
    st.caption('Experimental combined replay: weekly signals, next-open execution, exposure caps, integer shares, gap handling, costs and conservative stops. No historical fundamentals or AI, no verified survivorship-free membership. This is not the archived 18.60% CAGR strategy.')
    if 'result' in st.session_state:
        _,_,_,frames,rd,source,_,run_cfg,_=st.session_state.result
        # Save mapping on the run from actual rows plus universe, not a shortlist.
        if 'mapping' in st.session_state and st.button('Replay last 12 completed weeks (may require many calculations)'):
            from portfolio import simulate
            if source=='Synthetic demo': frames={s:f for s,f in frames.items() if s.startswith('BROAD_')}
            p=st.progress(0); out=simulate(frames,st.session_state['mapping'],rd-timedelta(weeks=12),rd,run_cfg,lambda i,n:p.progress(i/max(n,1))); p.empty(); st.session_state['portfolio_result']=out
        if 'portfolio_result' in st.session_state:
            eq,tr,signals,stats=st.session_state['portfolio_result']; st.write(stats); st.line_chart(eq.equity); st.dataframe(tr); st.dataframe(signals); st.download_button('Export portfolio equity',eq.to_csv(),'abms_portfolio_equity.csv')
