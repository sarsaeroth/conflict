# Does military training export influence?

**Status:** eight questions tested and written up in [`notebooks/training_influence.ipynb`](notebooks/training_influence.ipynb) (scripts 01-14 and 99; built by `.work/tools/nb_training.py`). Twelve of 43 designed tests survive the usual correction and five the strictest one (`artifacts/headline_tests_adjusted.csv`). Other questions and data tasks are filed as child issues. Tracked as `conflict-zdj.9` (`bd show conflict-zdj.9`).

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

**Third result: does training rise after a rival attacks?** (design in `conflict-zdj.9.16`; step 05; `artifacts/attacked_*.csv`)
- No. In the three years after a US rival used force against a state, US officer training (IMET, 1970-2009; 64 countries hit) was no higher (x1.14, p = 0.35), and neither was all training in 1999-2017 (x1.06, p = 0.81; 19 countries). Nor after another state's use of force.
- The Ukraine and Georgia rise seen in step 04 does not generalise. Added afterwards: with only deadly disputes counted, all training is x1.30 (p = 0.09, 13 countries).
- Most recorded uses of force are small, and the dispute file ends in 2014.

**Fourth result: which comes first, votes or training?** (design in `conflict-zdj.9.6`; step 06; `artifacts/programme_*.csv`)
- Training is not followed by closer UN voting with the US: not officer training 1970-2009 (p = 0.07, in the wrong direction), not training in the US as against at home (p = 0.65), not programmes with a human-rights or democracy aim (p = 0.83).
- States that got more training had moved toward the US over the five years before (officers 1970-2009, p < 0.001). Votes move first.
- This differs from Martinez Machain (2021), whose paper is paywalled and was read by abstract only.

**Fifth result: do arms purchases follow training?** (design in `conflict-zdj.9.7`; steps 07-08; `artifacts/arms_tests.csv`)
- In the designed test, yes; but the result is not secure (see the last point). One standard deviation more IMET officers (1970-2009) is followed by a US share of arms imports 4.4 points higher over the next five years (p < 0.001), and a Soviet or Russian share 4.0 points lower (p < 0.001); all trainees 1999-2018: 3.3 points (p = 0.003). All three survive correction.
- The share was already rising in the five years before; the result holds with that earlier movement held fixed (added afterwards).
- Arms sales often come with training attached, so for all trainees part of this is one purchase seen twice; IMET is grant aid and separate from sales.
- Check added on 21 December 2026 after a methods reading (design and rule in `conflict-ezz.1`; step 14; `artifacts/level_bias_checks.csv`). Holding the starting level fixed beside country effects can bias a short panel. Three checks support the result: one window per five years (+3.7 points, p = 0.005; Soviet or Russian share -4.9, p = 0.002), a split-panel jackknife (+5.2 and -5.5), and made-up data with no effect (nothing found). The fourth does not: with country effects and no starting level the US share is 2.3 points lower (p = 0.014), with the level and no country effects 0.4 higher (p = 0.64), so the designed estimate lies outside the range that should contain it. By the rule set beforehand the result does not stand. The votes null is unaffected.

**Sixth result: coups** (design in `conflict-zdj.9.8`; step 09; `artifacts/coup_tests.csv`)
- Savage and Caverley's result repeats on their file, though smaller on complete rows (odds ratio 1.47, p = 0.039, against their doubling), and it holds within countries: a year after any IMET students, a military-backed coup attempt is 2.3 points likelier, on a base of 4.1% (p = 0.005). All programmes, 1999-2018: same direction, p = 0.055.
- Added afterwards: the link is confined to the five years after an earlier attempt. Outside those years there is none (p = 0.56; 82 attempts). Training does not predict a first coup; it goes with repeat coups in states already unstable.

**Seventh result: when training is cut off** (design in `conflict-zdj.9.10`; step 11; `artifacts/cut_off_*.csv`)
- The 2003 cut to twelve Latin American and Caribbean states (over the International Criminal Court): no clear drift against the 20 other states of the region. Vote distance +0.11 (p = 0.10); US arms share p = 0.52; Russian plus Chinese share p = 0.24. The cut states had been moving toward the US beforehand (p = 0.06), so the groups were not on one path. Only large effects could have shown.
- All 63 cut-offs 1970-2009: vote distance +0.08 (p = 0.043; 0.22 after correction). It sits in cut-offs within two years of a coup attempt (+0.22, p = 0.009), not the others (p = 0.45).

**Eighth result: training beside arms, troops, exercises and pacts** (designs in `conflict-zdj.9.12` and `.9.13`; steps 12-13; `artifacts/instruments_*.csv`)
- None of the five is followed by closer UN voting, 1980-2009 (all five together p = 0.10). More troops are followed by votes slightly further away (p = 0.028, not surviving correction).
- They come together: 0.39 SD more officer training where there is a defence pact (p < 0.001). Pacts and officer training go to democracies; arms, troops and exercises do not depend on regime.
- Within a country, officer training falls as the Soviet or Russian share of its arms rises (p < 0.001; both before and after 1991, added afterwards). Still, half of Moscow's arms clients had US-trained officers.
- "When rivals both train" (`conflict-zdj.9.9`) stays open: no open training data for a rival.

- Limits: for China and Russia a general score of signalled support stands in for training, because no open training data was found; it ends in 2012.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
