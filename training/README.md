# Does military training export influence?

**Status:** two questions tested (scripts 01-04); no notebook yet. Other questions and data tasks are filed as child issues. Tracked as `conflict-zdj.9` (`bd show conflict-zdj.9`).

**General question.** Which security goods buy influence: training, arms, troops stationed, or guarantees? Training is one instrument among several a major power can give, and Russia and China give others (private military contractors, police training).

**Starting case.** Martinez Machain (2021) treats US training of foreign officers as soft power. Extend to other providers (Russia, China, France, the United Kingdom) and to more outcomes: alignment, arms purchases, coups.

**Data to find or build.** US training: the Security Force Monitor database (2001 on, free) and IMTAD-USA (1999-2016). Nothing found for Russian, Chinese, French or British training, so the comparison across providers may not be possible. Outcomes: UN voting, arms transfers, coups.

**First result: ideology or trade?** (design in `conflict-zdj.9.14`; `artifacts/selection_tests.csv`, `what_follows_tests.csv`, `added_checks.csv`)
- US training (1999-2018) and US support (1950-2012) go to states that vote with the US at the UN (p = 0.007 and p < 0.001; 0.036 and < 0.001 after correction), not to states that trade more with it (p = 0.10 and 0.95). The same holds within countries over time.
- Russian support goes with both votes and trade (p = 0.006 and 0.002). Seen afterwards: votes in Soviet times, trade since 1992.
- Chinese support (1972-2012) goes clearly with neither.
- Neither votes nor trade move toward the US in the five years after more US training, once a country's starting position is held fixed (p = 0.84 and 0.66).

**Second result: protection or ideology?** (design in `conflict-zdj.9.15`; step 04; `artifacts/protection_*.csv`)
- With UN votes held fixed, neither nearness to a US rival (p = 0.53) nor regime type (p = 0.35) predicts US training; votes do (p = 0.033). Both regime (p < 0.001) and nearness to a rival (p = 0.025) predict the votes.
- Nearness to a rival matters more for autocracies than for democracies (p = 0.011; 0.064 after correction).
- No average rise among Russia's 13 non-NATO neighbours after 2014 (p = 0.89) or the 7 states in dispute with China after 2012 (p = 0.66); only a doubling or more would have shown. Seen afterwards: the rise near Russia is Ukraine and Georgia alone.
- NATO members, Japan, Australia and New Zealand are missing from the data after 2000.

- Limits: for China and Russia a general score of signalled support stands in for training, because no open training data was found; it ends in 2012.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
