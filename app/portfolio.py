"""Forward chronological research portfolio replay; experimental technical + proxy market and sector only."""
import math
import numpy as np
import pandas as pd
from engine import clean,gate
from daily import pipeline
from market import latest_week

def simulate(frames,mapping,start,cutoff,cfg,progress=lambda i,n:None):
    # Current fixed supplied universe, explicitly not survivorship-free.
    raw={}; errors={}
    for s,f in frames.items():
        try: raw[s]=clean(f,cutoff)
        except (ValueError,TypeError): errors[s]='Invalid input'
    sessions=sorted(set().union(*(set(f.index) for f in raw.values()))) if raw else []
    sessions=[t for t in sessions if pd.Timestamp(start)<=t<=pd.Timestamp(cutoff)]
    if not sessions: raise ValueError('No sessions in replay window')
    cash=float(cfg['initial_capital']); positions={}; cooldown={}; marks={}; trades=[]; curve=[]; signals=[]; pending=[]; cap=0; cashcall=False; cost=cfg['round_trip_cost_pct']/200
    def exit_pos(sym,t,price,reason):
        nonlocal cash
        p=positions.pop(sym); cash+=p['qty']*price*(1-cost); cooldown[sym]=t+pd.Timedelta(weeks=26)
        trades.append({'symbol':sym,'entry_date':str(p['date'].date()),'exit_date':str(t.date()),'entry':p['price'],'exit':price,'qty':p['qty'],'reason':reason,'net_pnl':p['qty']*(price*(1-cost)-p['price']*(1+cost))})
    for j,t in enumerate(sessions):
        bars={s:f.loc[t] for s,f in raw.items() if t in f.index}
        # Execute previous Friday signal only at a subsequent open. No use of same-day close.
        for s in list(positions):
            if s not in bars: continue
            p=positions[s]; o=bars[s].open
            if cashcall: exit_pos(s,t,o,'Market protection')
            elif o<=p['stop']: exit_pos(s,t,o,'Gap stop')
            elif o>=p['target']: exit_pos(s,t,o,'Gap target')
        cashcall=bool(cashcall and positions)
        value=cash+sum(p['qty']*(bars[s].open if s in bars else marks.get(s,p['price'])) for s,p in positions.items())
        for a in pending:
            s=a['symbol']
            if cashcall or s in positions or s not in bars or t<cooldown.get(s,pd.Timestamp.min) or len(positions)>=10: continue
            o=float(bars[s].open)
            # Gap beyond entry zone rejects execution; gap below pivot also rejects.
            if not a['entry_pivot']<=o<=a['entry_ceiling']: continue
            current=sum(p['qty']*(bars[x].open if x in bars else marks.get(x,p['price'])) for x,p in positions.items())
            budget=min(cash,max(0,value*cap/100-current),value*cfg['position_pct']/100)
            q=math.floor(budget/(o*(1+cost)))
            if q<1: continue
            cash-=q*o*(1+cost); positions[s]={'qty':q,'price':o,'date':t,'stop':o*(1-cfg['stop_pct']/100),'target':o*(1+cfg['target_pct']/100),'sessions':0}
        pending=[]
        for s in list(positions):
            if s not in bars: continue
            p=positions[s]; bar=bars[s]; p['sessions']+=1
            if bar.low<=p['stop']: exit_pos(s,t,p['stop'],'Stop, conservative both-touch')
            elif bar.high>=p['target']: exit_pos(s,t,p['target'],'Target')
            elif p['sessions']>=cfg['max_sessions']: exit_pos(s,t,bar.close,'Time exit')
        marks.update({s:float(b.close) for s,b in bars.items()})
        equity=cash+sum(p['qty']*marks.get(s,p['price']) for s,p in positions.items())
        curve.append({'date':t,'equity':equity,'cash':cash,'positions':len(positions)})
        if t.weekday()==4:
            rows,market,sectors=pipeline(frames,mapping,t.date(),cfg)
            _,cap=gate(market.get('S'),market.get('R')); cashcall=bool(market.get('R') is not None and market['R']<2.5)
            pending=[a for a in rows if a['research_status'].endswith('— research') and a.get('signal_week')==str(t.date())] if cap and not cashcall else []
            signals.append({'date':t,'S':market.get('S'),'R':market.get('R'),'cap':cap,'candidates':len(pending)})
        progress(j+1,len(sessions))
    eq=pd.DataFrame(curve).set_index('date'); eq['drawdown_pct']=100*(eq.equity/eq.equity.cummax()-1)
    return eq,pd.DataFrame(trades),pd.DataFrame(signals),{'return_pct':100*(eq.equity.iloc[-1]/cfg['initial_capital']-1),'max_drawdown_pct':float(eq.drawdown_pct.min()),'closed_trades':len(trades),'open_positions':len(positions),'excluded':len(errors)}
