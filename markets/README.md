# Do markets know who will win?

**Status:** data collection and first analysis done; research questions and data tasks are filed as child issues. Tracked as `conflict-zdj.2` (`bd show conflict-zdj.2`).

**Scope of venues.** Polymarket and Kalshi are two examples, not the limit. The project covers any market that has put a price on a conflict event: other prediction venues (PredictIt, Betfair, Manifold, Metaculus, the defunct Intrade), and conventional markets that price war (bonds, war-risk shipping insurance, oil, currencies, defence shares).

What counts is that the price is set between private parties with money at stake, not by buying an asset from a government. Venues by type, each filed as a data task:

| Type | Examples | Why it is worth having |
|---|---|---|
| Prediction exchanges | Polymarket, Kalshi, PredictIt, Betfair, Smarkets, Intrade (defunct) | A direct probability on a named event |
| Play-money forecasting | Manifold, Metaculus | Reaches back before 2025; tests whether money matters |
| Street currency rates | Iranian rial, ruble and hryvnia cash and stablecoin rates, Lebanese lira | What a belligerent's own population thinks, daily, across many wars |
| Historical currency and note markets | Greenback gold price 1862-65, Confederate notes, belligerents' bonds and notes in neutral Zurich and Stockholm 1939-45 | The same idea a century earlier, with dated turning points already in the literature |
| Round-the-clock crypto derivatives | Oil and gold perpetual futures on Hyperliquid and Binance | Open at weekends, when strikes often happen and other markets are shut |
| Informal wartime prices | Black-market rifle prices, smugglers' fees, draft-exemption prices | Thin, but priced by people inside the war |

**General question.** Can a crowd with money at stake forecast political violence better than structural indicators or experts? If so, the information that bargaining theory treats as private was not private. Wars are one case; coups, leader exits and election violence are others.

**Starting case.** Pre-war capability ratios rank the eventual winner of a war correctly 64 to 73% of the time (see `economy/`). Do markets do better? For recent wars, prediction-market contracts on ceasefires, strikes and outcomes; for older wars, sovereign bond yields at the outbreak.

**Data to find or build.** Polymarket and Kalshi archives of settled contracts (public APIs, not yet tested; how many conflict contracts they hold is unknown). For older wars, the Meyer, Reinhart and Trebesch monthly bond prices, 1815-2016. Federle et al. (2026) already study how bond markets price war, so the question here is narrower: whether prices pick the winner.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).

## State on 2026-12-14

Steps 01, 02, 04 and 06 are downloads: their snapshots in `data/raw/` are the source files, and re-running them changes counts. Steps 03 and 05 read only the snapshots.

| Step | What it does |
|---|---|
| `01_download_polymarket.py` | 3,975 closed events (25,797 contracts) under conflict-related tags |
| `02_download_kalshi.py` | 1,784 finished contracts in 200 series |
| `03_code_contracts.py` | One table of contracts, coded by kind of event from the wording |
| `04_download_prices.py` | Price paths for the 4,047 contracts tested |
| `05_calibration.py` | Calibration, bias and skill against a base rate |
| `06_download_manifold.py` | 8,501 resolved Manifold questions (play money, from 2022); not yet coded |

First result (`artifacts/calibration_scores.csv`, `fig_calibration.png`): a week after opening, conflict contracts were priced at 0.285 on average and 27.9% resolved yes; the market's error was lower than a base-rate forecast's (Brier 0.139 against 0.196).
