# Do markets know who will win?

**Status:** not started. Tracked as `conflict-zdj.2` (`bd show conflict-zdj.2`).

**Question.** Pre-war capability ratios rank the eventual winner of a war correctly 64 to 73% of the time (see `economy/`). Do markets do better? For recent wars, prediction-market contracts on ceasefires, strikes and outcomes; for older wars, sovereign bond yields at the outbreak.

**Data to find or build.** Polymarket and Kalshi archives of settled contracts (public APIs, not yet tested; how many geopolitical contracts they hold is unknown). A source for historical sovereign bond yields has not been found.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
