# Do markets know who will win?

**Status:** analysis and notebook done for prediction markets (`notebooks/prediction_markets.ipynb`, the place to start). The question in the title is tested on bond prices for 27 older wars (steps 24 to 28): no reliable sign that markets knew, and the answer depends on how the wars are coded. Remaining questions and data tasks are filed as child issues. Tracked as `conflict-zdj.2` (`bd show conflict-zdj.2`).

**Scope of venues.** Polymarket is the main source so far, not the limit. The project covers any market that has put a price on a conflict event: other prediction venues (PredictIt, Betfair, Manifold, Metaculus, the defunct Intrade), and conventional markets that price war (bonds, war-risk shipping insurance, oil, currencies, defence shares).

What counts is that the price is set between private parties with money at stake, not by buying an asset from a government. Venues by type, each filed as a data task:

| Type | Examples | Why it is worth having |
|---|---|---|
| Prediction exchanges | Polymarket, Opinion, PredictIt, Betfair, Smarkets, Intrade (defunct) | A direct probability on a named event |
| Play-money forecasting | Manifold, Metaculus | Reaches back before 2025; tests whether money matters |
| Street currency rates | Iranian rial, ruble and hryvnia cash and stablecoin rates, Lebanese lira | What a belligerent's own population thinks, daily, across many wars |
| Historical currency and note markets | Greenback gold price 1862-65, Confederate notes, belligerents' bonds and notes in neutral Zurich and Stockholm 1939-45 | The same idea a century earlier, with dated turning points already in the literature |
| Round-the-clock crypto derivatives | Oil and gold perpetual futures on Hyperliquid and Binance | Open at weekends, when strikes often happen and other markets are shut |
| Informal wartime prices | Black-market rifle prices, smugglers' fees, draft-exemption prices | Thin, but priced by people inside the war |

**General question.** Can a crowd with money at stake forecast political violence better than structural indicators or experts? If so, the information that bargaining theory treats as private was not private. Wars are one case; coups, leader exits and election violence are others.

**Starting case.** Pre-war capability ratios rank the eventual winner of a war correctly 64 to 73% of the time (see `economy/`). Do markets do better? For recent wars, prediction-market contracts on ceasefires, strikes and outcomes; for older wars, sovereign bond yields at the outbreak.

**Data to find or build.** Archives of settled prediction-market contracts (steps 01 to 14 below). For older wars, the Meyer, Reinhart and Trebesch monthly bond prices, 1815-2016. Federle et al. (2026) already study how bond markets price war, so the question here is narrower: whether prices pick the winner.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).

## State on 2026-12-15

Steps 01, 04 and 06 are downloads: their snapshots in `data/raw/` are the source files, and re-running them changes counts. Steps 03 and 05 read only the snapshots.

| Step | What it does |
|---|---|
| `01_download_polymarket.py` | 3,975 closed events (25,797 contracts) under conflict-related tags |
| `03_code_contracts.py` | One table of contracts, coded by kind of event from the wording |
| `04_download_prices.py` | Price paths for the 3,612 contracts tested |
| `05_calibration.py` | Calibration, bias and skill against a base rate |
| `06_download_manifold.py` | 8,501 resolved Manifold questions (play money, from 2022) |
| `07_street_rial.py`, `08_download_crypto.py`, `10_iran_cross_market.py` | Tehran street rate, round-the-clock oil, gold and bitcoin, and how they moved with the prediction exchange in the 2026 Iran war |
| `09_manifold_contracts.py` | Manifold questions coded by kind, with price paths |
| `11_download_opinion.py` | 125 politics markets from Opinion; not yet joined to the rest |
| `12_download_goodjudgment.py` | The Good Judgment Project archive, 2011-2015 (public domain) |
| `13_goodjudgment_forecasts.py` | Market price and poll on 303 of its questions at the times step 05 uses; conflict questions coded by hand |
| `14_market_against_poll.py` | Market against poll on the same questions |
| `15_overpricing.py` | Are likely-looking events overpriced? Every price band tested together, with Manifold and the Good Judgment Project as checks |
| `16_same_question.py` | The same question on Manifold and Polymarket: price, accuracy and bias, and step 15's bias split by year |
| `17_download_ucdp.py` | UCDP conflict events by theatre and day (CC BY 4.0) |
| `18_learning_or_violence.py` | Did the bias shrink because forecasters improved or because the world got more violent? |
| `19_download_bets.py` | Who bet what on 1,057 Manifold questions: 373,028 bets by 15,853 traders, kept under running numbers instead of user ids |
| `20_same_traders.py` | Did the traders change, did they learn, or did the questions change? |
| `21_download_coverage.py` | News coverage of each conflict by day (GDELT) and Wikipedia page views (CC0), October 2021 to December 2026 |
| `22_hype.py` | Does news coverage or public attention go with overpriced questions? |
| `23_long_wars.py` | Are questions about long-running wars the overpriced ones? |
| `24_download_bonds.py` | Monthly government bond prices, 1822-1980, 54 countries (Meyer, Reinhart and Trebesch 2022, CC0) |
| `25_bonds_and_winners.py` | Did bond prices pick the winner of a war, before it, at the outbreak or during it? Needs `economy/` steps 00 and 01 |
| `26_download_more_bonds.py` | London prices 1869-1929 (Yale) and US federal debt (Hall, Payne and Sargent); neither may be passed on |
| `27_more_bonds.py` | Five more wars, for 27; the headline version of step 25's tests |
| `28_wars_open.py` | The same wars from open pages: a table by war that can be published, and a check on the coding |
| `29_by_theatre.py` | Four accuracy tests repeated with whole wars as the resampling unit (six minutes): nothing changes |
| `99_headline_tests.py` | One test per claim, 36 in all, corrected together: 13 survive (`artifacts/headline_tests_adjusted.csv`) |

First result (`artifacts/calibration_scores.csv`, `fig_calibration.png`): a week after opening, 2,277 conflict contracts in 885 events were priced at 0.277 on average and 28.5% resolved yes; the market's error was lower than a base-rate forecast's (Brier 0.137 against 0.199). Figures before 2026-12-15 left out 141 contracts that closed within a day of the reading, including 47 priced above 30% that all came true; that rule was wrong and is gone.

Second result (`artifacts/gjp_market_against_poll.csv`, `fig_gjp_market_against_poll.png`): on 193 questions from 2012-2015, a week after opening, play-money markets forecast better than the plain average of a poll (Brier 0.146 against 0.164, p = 0.011). The lead disappears once the poll's average is pushed away from 50% by a factor fixed in advance (0.135, p = 0.061 in the poll's favour), and superforecasters beat the market (0.106, p < 0.001). On the 41 conflict questions the order is the same, but market against poll is not significant (p = 0.26) and the market does not beat a base rate (0.137 against 0.149, p = 0.77). Only 7 of the 41 resolved yes.

## What is not in the repository

The terms of Polymarket, Manifold and Opinion give no permission to republish their data (read 2026-12-15; quoted in each folder's `SOURCE.txt`). Their files, and tables here with one row per contract, are git-ignored. Run steps 01, 04, 06, 09, 11 and 19 to fetch a current copy; counts will differ from the results above, which come from the copies of 14-15 December 2026. Kalshi was used at first and dropped on 2026-12-15, because its terms forbid storing its data for anything but trading there; step number 02 is unused for that reason. The Good Judgment Project's larger files are ignored only for size; step 12 fetches identical copies.

Third result (`artifacts/overpricing_tests.csv`, `overpricing_bands.csv`, `fig_overpricing.png`): no evidence that Polymarket overprices likely-looking conflict events. Contracts at 70-85% averaged 77% and came true 69% of the time (123 contracts, 89 events; p = 0.17 alone, 0.67 allowing for the eight bands looked at), and across everything at 50% or more the gap is 2 points (p = 0.56). The band is thin: only a gap of about 15 points would have been found reliably. Manifold's play-money conflict questions are different: 'yes' was overpriced by 12 points on average (925 questions, p < 0.001), and in the 70-85% band 53% came true. The Good Judgment Project's play-money markets, on all subjects, lean the same way by 14 points (193 questions, p < 0.001). The venues cover different questions and years; the fourth result shows that this, not real money, accounts for the difference.

Fourth result (`artifacts/same_question_tests.csv`, `bias_by_year.csv`, `fig_same_question.png`): on the same question the two sites price alike. Of 115 hand-made pairs, 111 could be read a day after both sites were trading: Manifold averaged 0.309 and Polymarket 0.307 (difference 0.2 points, 95% interval -1.3 to +1.9; p = 0.82 by event, 0.76 by topic). Single pairs differ by 7.4 points on average, in both directions. Accuracy is close too (Brier 0.162 against 0.155, p = 0.45 by event, 0.15 by topic); Polymarket is ahead in all eight versions, but no version is significant by event. Manifold's larger bias in step 15 goes with the years it covers. Comparing questions settled within 180 days of opening, both sites overpriced those opened in 2024 (Manifold by 11 points, p = 0.001; Polymarket by 10, p = 0.004) and neither clearly did in 2026 (3 points over and 1 point under, p = 0.58 for each). (A first version of this split, on 2026-12-15, had no such rule. Recent questions can settle early as yes but not as no, which made 2026 look underpriced by 4 points on Polymarket; it was wrong to say that opposite errors cancel out.) The split by year was made after seeing the pairs, and each year holds only a few big situations. Manifold traders can copy Polymarket's price, so agreement between the sites is not independent evidence.

Fifth result (`artifacts/learning_tests.csv`, `learning_by_year.csv`, `fig_learning_or_violence.png`): a more violent world does not explain why the overpricing shrank. That would push questions about escalation and questions about calm (ceasefires, withdrawals) in opposite directions. Instead both moved the same way, by 4.9 points a year (p = 0.005) and 8.5 points a year (p = 0.013); the two trends do not differ (p = 0.36, though the interval is wide, -10 to +4 points). Holding the change in real events fixed (UCDP, 30 days after the reading against 90 before) leaves the overall trend almost as it was: 5.6 points a year becomes 5.0 (p = 0.002). The change in events itself does not clearly predict the errors (escalation p = 0.11, calm p = 0.97). This test does not show what did change; the sixth result takes that up. Weak spots: for calm questions alone the trend is not significant on Manifold (p = 0.13) or in the check by scheduled end (p = 0.29), and on Taiwan and Korea, where there was no fighting, it is not significant either (p = 0.08, 51 questions).

Sixth result (`artifacts/same_traders_tests.csv`, `same_traders_by_year.csv`, `error_by_theatre.csv`, `fig_same_traders.png`, `fig_error_by_conflict.png`): on Manifold, the overpricing shrank because the questions moved to a different war, with no sign that the traders improved. 519 questions, and the 6,180 people who traded on them in the first week.

- *Turnover is not the reason.* Following the same people, the error shrinks by 4.0 points a year (p = 0.018), no less than across everyone (3.2). Turnover accounts for -0.8 (95% interval -3.3 to +1.5, p = 0.55).
- *No sign of learning.* Compared with others on the same question, people did not do better as they gained experience (change in gain per share -0.015 for ten times more questions, -0.044 to +0.016, p = 0.30). Experienced traders do earn more than new ones on the same question (0.038 a share, p = 0.001), but that gap looks like who stays, not what they learn.
- *The questions are.* A constant for each theatre takes Manifold's trend from 3.9 points a year to 0.8 (p = 0.61); the part removed is 3.1 (0.5 to 5.8, p = 0.028). Ukraine and Gaza questions were overpriced by 11 to 19 points in every year from 2022 to 2025; Iran questions, most of the 2026 sample, were close to right from 2024.
- *Polymarket is different.* There the trend stays at 6.8 points a year inside each theatre (p = 0.001), against 7.2 without the split. Why is open: its traders were not followed.

The theatre split was chosen after a first look, as one of three parts of "kind of question". The planned control, all the parts together, removed 1.7 points and was not significant (p = 0.33), so the Manifold explanation is a lead and not a settled result. It also fails the correction over all headline tests (step 99: 0.072). Why Iran was priced better than Ukraine and Gaza is not shown. Traders on one question share nearly the same price, so the first test rules out turnover but is no evidence of learning. One play-money site, 57 questions from 2022.

Correction, 2026-12-15: step 09 took the first instead of the last of several Manifold bets in the same second. That changed 2.4% of the price readings. The results above are re-run; no conclusion changed, the largest change to a yearly figure was 0.3 points, and only the two thinnest Manifold price bands (above 85%, 32 questions) moved by more than a point.

Seventh result (`artifacts/hype_tests.csv`, `hype_timing.csv`, `hype_by_theatre.csv`, `fig_hype.png`, `fig_hype_timing.png`): news coverage does not explain why Manifold overpriced Ukraine and Gaza and not Iran. The tests were fixed before coverage was set against prices.

- *The gap between wars.* In the week before each price was read, Iran took up as much of the news (5.2% of articles) as Ukraine (4.8%) and Gaza (6.1%). Coverage predicts 0.1 points of the 14.3-point gap in error (95% interval -3.4 to +2.6). Wikipedia page views give the same answer.
- *Hype within a war.* Twice the usual coverage goes with 2 points more overpricing, holding deadly events fixed, but that is not significant (p = 0.26; interval from 6 points more to 1 less), and it vanishes with a 14-day window. Page views: p = 0.31.
- *Type of news: a hint.* Twice the coverage of a question's own kind (fighting for escalation questions, talks for ceasefire questions) goes with 3.2 points more overpricing (p = 0.036), and coverage of the other kind with none. But the interval over theatre-quarters includes zero (7.6 more to 1.0 less), and the difference between the two kinds, which is the real test, is not significant on both sites together (p = 0.14; Manifold alone 0.033, Polymarket alone 0.41).
- *Timing.* Prices and coverage of the same kind move together on the same day (correlation 0.16, p < 0.001) and coverage also rises the day after prices (0.07, p < 0.001). A rise in coverage does not precede prices by one to three days (p = 0.36 or more, allowing for the seven days looked at). So prices answer events at least as fast as the articles do; days cannot show the order within a day.

Limits: GDELT has no files for 14 June to 1 July 2025, most of that month's Israel-Iran war, so 61 of 2,016 questions drop out of the coverage tests. It is coded by machine from news sites, with no broadcasts or social media, so hype spread there is not tested. Why Ukraine and Gaza were overpriced remains open.

Eighth result (`artifacts/long_war_tests.csv`, `long_war_by_age.csv`, `fig_long_wars.png`): questions about long wars were overpriced more than the rest, but not shown to be so because the war was long.

- *Between wars, yes.* In wars that had run for 180 days or more, the error was 8.9 points worse than elsewhere (p = 0.004; Manifold 10.8, Polymarket 8.3). This mostly restates the sixth result, because long wars here are almost only Ukraine and Gaza. Without Ukraine it is 5.6 points and not significant (p = 0.14).
- *Inside a war, no sign of it.* The same theatre is no worse after 180 days than before (0.5 points better, p = 0.95), and the error does not grow with the age of the war (p = 0.45). On Manifold, Gaza was overpriced by 19 points in its first 180 days and 12 after. The interval is wide (19 points worse to 13 better), so an effect is not ruled out, but the estimate predicts none of the gap between Iran and the other two (-0.4 of 12.6 points).
- *Prices did not tell the wars apart.* Questions on long wars were priced like the rest (1.6 points higher, p = 0.59) but came true less often (7.4 points, p = 0.042). That pattern is clear on Manifold (p = 0.020) and not on Polymarket alone (p = 0.14).
- *Continuity questions* (26, where 'yes' means things stay as they are) should have been underpriced. They were not (-1.4 points, p = 0.85), though that is too few to say much.

Error here refers to the side of a question that means a change, so Iran's gap differs slightly from the sixth and seventh results. With two long wars, nothing that Ukraine and Gaza share can be told apart from war length. Steps 18 to 23 have tried five explanations on the same questions; a sixth found here would need checking on questions not yet asked.

Ninth result (`artifacts/bond_tests_27.csv`, `bond_wars_open.csv`, `bond_wars_open_tests.csv`, `fig_bonds_by_war.png`): bond markets gave no reliable sign of who would win, and the answer depends on how the wars are coded. 27 wars, 1846-1956; the 22 covered by the main source alone are in `bond_tests.csv`.

- *Before the war:* the side with the lower yield won 19 of 27 (p = 0.052; 0.125 corrected). Without two wars resting on repudiated Soviet debt, 19 of 25 (p = 0.015).
- *At the outbreak:* the side whose bonds held up better won 13 of 25 (p = 1.0).
- *Last months:* over 43 wars with at least one side priced, losers' bonds had fallen 16 log points further than winners' (p = 0.003; 0.011 corrected); 10 with two or more bonds a side (p = 0.051). The winner's lead did not grow measurably inside wars (p = 0.51).
- *Strength, same wars:* larger military spending won 16 of 19 (p = 0.004), GDP 14 of 22, overall capability 16 of 27.
- *With open dates and winners:* 17 of 24 before the war (p = 0.064), 16 of 22 at the outbreak (p = 0.053), 17 of 20 in the last months (p = 0.003). Dates and winners matter about equally. This list was coded after the first results were seen.

Only a market right 20 times in 27 would have stood out. A bond prices being paid, not winning. `bond_wars.csv` and `bond_wars_27.csv` copy Correlates of War fields and are git-ignored; `bond_wars_open.csv` is the version that can be shared.
