# Do markets know who will win?

**Status:** not started; research questions and data tasks are filed as child issues. Tracked as `conflict-zdj.2` (`bd show conflict-zdj.2`).

**Scope of venues.** Polymarket and Kalshi are two examples, not the limit. The project covers any market that has put a price on a conflict event: other prediction venues (PredictIt, Betfair, Manifold, Metaculus, the defunct Intrade), and conventional markets that price war (bonds, war-risk shipping insurance, oil, currencies, defence shares).

**General question.** Can a crowd with money at stake forecast political violence better than structural indicators or experts? If so, the information that bargaining theory treats as private was not private. Wars are one case; coups, leader exits and election violence are others.

**Starting case.** Pre-war capability ratios rank the eventual winner of a war correctly 64 to 73% of the time (see `economy/`). Do markets do better? For recent wars, prediction-market contracts on ceasefires, strikes and outcomes; for older wars, sovereign bond yields at the outbreak.

**Data to find or build.** Polymarket and Kalshi archives of settled contracts (public APIs, not yet tested; how many conflict contracts they hold is unknown). For older wars, the Meyer, Reinhart and Trebesch monthly bond prices, 1815-2016. Federle et al. (2026) already study how bond markets price war, so the question here is narrower: whether prices pick the winner.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
