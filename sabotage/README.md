# Gray-zone sabotage as a sequence

**Status:** analysis and notebook complete for Russia in Europe (`notebooks/sabotage.ipynb`), with China's daily pressure series as a first comparison and a provisional comparison across eight senders. Tracked as `conflict-zdj.1` (`bd show conflict-zdj.1`).

**General question.** How do states answer deniable coercion below the threshold of war, and does answering deter it? Russian sabotage in Europe is one case; cyber operations (cyber/) are another. Others: Chinese air and maritime pressure on Taiwan and in the South China Sea, Iranian plots abroad, North Korean provocations.

**Starting case.** Cable cuts, arson, jamming and similar acts attributed to states in Europe since 2022 form an incident series. Are they answered, in kind or otherwise? Do they follow decisions on aid to Ukraine? Do the published incident lists agree with each other?

**Data.**

| Source | State | What it is |
|---|---|---|
| Leiden, *Russian Operations Against Europe* (Schuurman 2024, Harvard Dataverse doi:10.7910/DVN/TQ0FMQ, version 4 of January 2026, CC BY 4.0) | In `data/raw/leiden/`; loaded by `scripts/01_load_leiden.py` | 146 operations, 2022-2025, dated to the month; 49 are spans of months; 79 excluded incidents with reasons |
| ICCT monitoring (CTC Sentinel, Nov/Dec 2026) | Totals only, in `data/raw/icct/aggregates.csv` | 186 officially attributed incidents to September 2026; the incident list is not published |
| Kiel Institute, Ukraine Support Tracker, release 32 (to October 2026) | Spreadsheet git-ignored in `data/raw/kiel/`; `scripts/02_aid_announcements.py` | 1,752 aid announcements by 44 donors, dated to the day; the first trigger series |
| ACLED, events tagged as suspected Russian activity | Ruled out: needs an account and key, so it is not open data | Day-level dates |
| IISS database, Soufan Center, Sahaidachnyi Security Center, AP, Eurovision News Spotlight | Not checked for downloads | Other lists named in the literature |

Every Leiden event was then coded by hand to the day, with the official response to it
(`data/raw/handcoded/`: four batches, `flags.csv`, the coders' notes and a blind re-check of 14 events).
`data/raw/comparison/countries.csv` is a provisional list of countries for the comparison across senders.

For seven other senders (Iran, Israel, China, Pakistan, North Korea, Belarus, India) no open dated list exists, so
lists were compiled for this project from public reporting (`data/raw/handcoded_senders/`: 493 rows, 2010-2026, a
source on every row; `BRIEF.md` is the coding rule, `SOURCE.txt` the status). With them are `flags.csv`
(campaigns, weak state direction), `attribution_source.csv` (who made each attribution: the target state, an ally,
a third state or media) and a blind re-check of 49 sampled acts (`recheck_notes.txt`). The lists are half to two
thirds complete by their coders' estimates: counts are floors. Target regime is the V-Dem electoral democracy
index from Our World in Data (`data/raw/regime_vdem_owid/`).

**Steps.** `01` load the list; `02` aid announcements; `03` who is targeted; `04` operations after aid, by month;
`05` how the list changed between editions; `06` merge the hand-coding, flags and effect tiers into
`data/processed/incidents.csv`; `07` how often and how fast acts are answered, and whether fewer follow;
`08` timing against aid by day, escalation, and the answer by kind of act; `09` figures; `11` daily series of
Chinese pressure on Taiwan and Japan; `12` whether it rises after listed events (`data/raw/triggers/`);
`13` China figures; `14` merge the sender lists with the Russian acts into `data/processed/acts_all_senders.csv`;
`15` across senders, whether acts are named and answered by kind of act, target regime and setting; `16` its figures;
`18` four checks suggested by the literature reading (re-tests, not in `99`). `19` democratic against autocratic senders (twelve lists; design in conflict-9q8). `99` all headline tests corrected together. Run them in order: `for s in sabotage/scripts/[0-9]*.py; do .venv/bin/python "$s"; done`.

**Findings so far** (tests and caveats in the notebook): a third of the list is doubtful or duplicated and its
latest year is half complete; targets are large and front-line states, not states that have just announced
aid; acts became more violent in 2024; the answer is arrests and statements, rarely a step against Russia;
no evidence that answering reduces later acts. China's aircraft near Taiwan rise after presidential transits of
the US and foreign warship passages, not after arms sales; its coast guard near the Senkakus answers nothing.
Across eight senders (provisional): the kind of act decides the answer and the target's regime does not.
Preparation caught before use brings arrests and seldom a step against the sender; interference brings almost no
arrests; democratic and autocratic targets name, arrest and answer at the same rates, and democracies are slower
to name. Ten of 41 headline tests survive correction (none of the China ones).

By regime of the sender (twelve senders; France, Ukraine, the United Kingdom and the United States added on 25 December 2026, one pass only):
no difference in the share of violent acts, in official attribution or in arrests (p=0.50, 0.58, 0.70); democracies later admit some acts
(8%) and autocracies none (p=0.003). After the results it was noticed that the democracies' listed acts are almost never on a democracy's
soil (1% against 62%): a lead, not a result.

**Data rule.** Only openly downloadable, redistributable data. Where a dataset is closed, figures printed in
published work are transcribed with their source (`data/raw/published_aggregates/`). Where no dataset exists, one is
compiled from public reporting with a source on every row.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
