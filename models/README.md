# Models

Each folder holds the research scripts for one part of the strategy.

| Folder | Question | What the tests showed |
|---|---|---|
| `1_market_score` | Should the portfolio add positions now? | Sets the exposure cap. Higher scores did not consistently predict fewer failed breakouts |
| `2_sector_rotation` | Does a strong sector help? | Not on its own. CAGR fell from 12.56% to 10.17% |
| `3_breakout_52w` | Which breakouts qualify, and in what order? | Core entry of the final strategy |
| `4_early_stage2` | Can recovering stocks be spotted before a breakout? | Watchlist experiment, kept out of the final strategy |
| `5_position_sizing` | How much capital per position? | Final strategy uses up to 10% each and ten holdings |
| `6_profit_booking` | Should winners be trimmed? | An early profit target cut 2019-2023 CAGR from 16.70% to 14.23%. The final version sells much smaller amounts |
| `7_ranking_from_past_signals` | Can completed past signals improve ranking? | A small adjustment is used in the final ranking |

## Running these scripts

They are exploratory records, not a package. Several load code from each other and expect every script to sit in one folder, along with NSE price files and intermediate CSVs that are not included. They will not run as they are. The app in `../app` does run.
