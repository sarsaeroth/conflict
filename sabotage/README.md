# Gray-zone sabotage as a sequence

**Status:** first analysis and notebook complete for Russia in Europe (`notebooks/sabotage.ipynb`); China is a first comparison; other senders are not run. Tracked as `conflict-zdj.1` (`bd show conflict-zdj.1`).

**General question.** How do states answer deniable coercion below the threshold of war, and does answering deter it? Russian sabotage in Europe is one case; cyber operations (cyber/) are another. Others: Chinese air and maritime pressure on Taiwan and in the South China Sea, Iranian plots abroad, North Korean provocations.

**Starting case.** Cable cuts, arson, jamming and similar acts attributed to states in Europe since 2022 form an incident series. Are they answered, in kind or otherwise? Do they follow decisions on aid to Ukraine? Do the published incident lists agree with each other?

**Data.**

| Source | State | What it is |
|---|---|---|
| Leiden, *Russian Operations Against Europe* (Schuurman 2024, Harvard Dataverse doi:10.7910/DVN/TQ0FMQ, version 4 of January 2026, CC BY 4.0) | In `data/raw/leiden/`; loaded by `scripts/01_load_leiden.py` | 146 operations, 2022-2025, dated to the month; 49 are spans of months; 79 excluded incidents with reasons |
| ICCT monitoring (CTC Sentinel, Nov/Dec 2026) | Totals only, in `data/raw/icct/aggregates.csv` | 186 officially attributed incidents to September 2026; the incident list is not published |
| Kiel Institute, Ukraine Support Tracker, release 32 (to October 2026) | Spreadsheet git-ignored in `data/raw/kiel/`; `scripts/02_aid_announcements.py` | 1,752 aid announcements by 44 donors, dated to the day; the first trigger series |
| ACLED, events tagged as suspected Russian activity | Not obtained: needs a free account and key | Day-level dates |
| IISS database, Soufan Center, Sahaidachnyi Security Center, AP, Eurovision News Spotlight | Not checked for downloads | Other lists named in the literature |

Every Leiden event was then coded by hand to the day, with the official response to it
(`data/raw/handcoded/`: four batches, `flags.csv`, the coders' notes and a blind re-check of 14 events).
`data/raw/comparison/countries.csv` is a provisional list of countries for the comparison across senders.

**Steps.** `01` load the list; `02` aid announcements; `03` who is targeted; `04` operations after aid, by month;
`05` how the list changed between editions; `06` merge the hand-coding, flags and effect tiers into
`data/processed/incidents.csv`; `07` how often and how fast acts are answered, and whether fewer follow;
`08` timing against aid by day, escalation, and the answer by kind of act; `09` figures; `11` daily series of
Chinese pressure on Taiwan and Japan; `12` whether it rises after listed events (`data/raw/triggers/`);
`13` China figures; `99` all headline tests corrected together. Run them in order: `for s in sabotage/scripts/[0-9]*.py; do .venv/bin/python "$s"; done`.

**Findings so far** (tests and caveats in the notebook): a third of the list is doubtful or duplicated and its
latest year is half complete; targets are large and front-line states, not states that have just announced
aid; acts became more violent in 2024; the answer is arrests and statements, rarely a step against Russia;
no evidence that answering reduces later acts. China's aircraft near Taiwan rise after presidential transits of
the US and foreign warship passages, not after arms sales; its coast guard near the Senkakus answers nothing.
Three of 26 headline tests survive correction (none of the China ones).

**Data rule.** Only openly downloadable, redistributable data. Where a dataset is closed, figures printed in
published work are transcribed with their source (`data/raw/published_aggregates/`).

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
