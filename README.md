# 52-week-high breakouts in Indian equities

A weekly Python backtest of NSE stocks closing above their previous 52-week high, January 2011 to November 2026.

**Question:** how much do trading costs and the starting date change the result?

> Historical simulation only. Not live performance and not investment advice.

## What is in this repo

| Folder | Contents |
|---|---|
| `app/` | Streamlit scanner for the Nifty 500 with a market score, sector scores, data checks, scan history and 34 tests |
| `models/` | Research scripts, grouped by model |
| `data/` | Downloads adjusted NSE prices from the public TejHQ dataset |
| `docs/` | One-page research summary |

TradingView versions are in [tradingview-indicators](https://github.com/Hard-890/tradingview-indicators).

## Run the app

Tested with Python 3.13. The demo uses synthetic data, so no account or API key is needed.

```bash
cd app
python -m pip install -r requirements.txt
python -m unittest discover
python -m streamlit run app.py
```

Choose **Synthetic demo**, then **Run daily scan**. Live data needs your own read-only Upstox token. The app cannot place orders.

The app is a later prototype with stricter entry limits. It does not reproduce the backtest below.

## Backtest rules

- **Entry:** weekly close above the prior 52-week high, above a rising 30-week average, and no more than 26% above that average.
- **Liquidity:** price of at least ₹50 and average daily turnover of at least ₹5 crore.
- **Ranking:** 26- and 52-week return divided by volatility, ranked within the same week.
- **Exposure:** a market score built from breadth, trend, breakout survival, volatility and net new highs sets the cap.
- **Sizing:** up to 10% per position and ten holdings.
- **Exit:** 10% stop, 182-day time limit or market exit signal, with small partial sales in stretched rallies.
- **Execution:** signals use completed weeks and fill at the next open.

## Results

385 closed trades. 50.91% were profitable at 0.30% cost.

| Round-trip cost | CAGR | Maximum drawdown |
|---|---|---|
| 0.30% | 18.60% | −16.22% |
| 0.60% | 17.86% | −17.17% |
| 1.00% | 16.88% | −18.41% |

| Fresh start (0.30% cost) | CAGR | Closed trades |
|---|---|---|
| 2011–2018 | 10.96% | 194 |
| 2019–2023 | 30.07% | 114 |
| 2024–Nov 2026 | 13.35% | 73 |

The result depends heavily on the period. 2019–2023 was far stronger than the years on either side.

## What did not work

In a separate ranking experiment, a sector-strength bonus cut CAGR from 12.56% to 10.17% and deepened maximum drawdown from −21.91% to −35.70%.

## Limitations

- **Many variants were tried.** One late study alone ran 712 replays, including controls and repeats, on the same history. The chosen settings were selected after seeing results, so expect weaker performance on new data.
- **Not reproducible from this repo alone.** The scripts need NSE price files and intermediate files that are not included.
- Delistings, symbol changes and corporate actions are only partly handled, so survivorship bias may remain.
- The simulation used fractional shares and did not model circuit limits or real slippage.
- The 2011-2026 result has no total-return benchmark comparison yet.

## Next steps

1. Rebuild the backtest as one script that runs from raw price files.
2. Compare it with the Nifty 500 total return index over the same dates.
3. Freeze the rules and log forward paper trades.

## Development

AI coding tools were used to help write this code.
