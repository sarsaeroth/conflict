# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## What this is

Quantitative political-science analysis of interstate conflict, in three parts:

| Part | Where | State |
|---|---|---|
| **P1** — cyber conflict: do states answer cyber operations? (DCID 2.0, EuRepoC 1.3, COW MID 5.0) | `cyber/` (`scripts/`, `notebooks/cyber_conflict.ipynb`, `artifacts/`) | Analysis and notebook complete |
| **Extension** — DCID + MITRE ATT&CK + MSTIC + hand-curated FVEY supplement, to correct DCID's espionage filter and end-2020 cutoff | `cyber/extension/` (see its `README.md`) | Built; open limitations tracked in beads |
| **Sabotage** — deniable operations below the threshold of war: signals or not, answered or not (Leiden list hand-coded to the day, Kiel aid tracker) | `sabotage/` (`scripts/`, `notebooks/sabotage.ipynb`, `artifacts/`) | Analysis and notebook complete for Russia in Europe, with China as a first comparison and a provisional comparison across eight senders |
| **Trade** — great-power influence over regional markets: WTO, Belt and Road, Huawei (GRT 2007 replication, CEPII gravity, AidData, UN voting, own Huawei decisions list) | `trade/` (`scripts/`, `notebooks/trade_influence.ipynb`, `artifacts/`) | Analysis and notebook complete; follow-up questions open |
| **Markets** — can prediction markets forecast conflict, and where do they go wrong (Polymarket, Manifold, Good Judgment Project, UCDP, GDELT) | `markets/` (`scripts/`, `notebooks/prediction_markets.ipynb`, `artifacts/`) | Analysis and notebook complete; follow-up questions open |
| **Drafting** — who fights instead of citizens: foreign recruits, military companies, Wagner (Grasmeder, CMAD, V-Dem, UCDP) | `drafting/` (`scripts/`, `notebooks/who_fights.ipynb`, `artifacts/`) | Analysis and two notebooks complete: `who_fights.ipynb` (which governments) and `who_fights_for_russia.ipynb` (regions, payments, foreign recruits); follow-up questions open |
| **Training** — does military training buy influence: whom the US trains and what follows (Joyce et al., IMTAD-USA, Savage and Caverley's IMET file, Major Protégé, SIPRI, Powell and Thyne) | `training/` (`scripts/`, `notebooks/training_influence.ipynb`, `artifacts/`) | Analysis and notebook complete; three central papers read by abstract only; follow-up questions open |
| **P2** — war economy: do the GDP ratio and the military-spending ratio decide who wins interstate wars? (COW wars + NMC + Maddison GDP + COW alliances + Major Protégé) | `economy/` (`scripts/`, `notebooks/war_economy.ipynb`, `artifacts/`) | Analysis and notebook complete; question confirmed by the user |

P1 and P2 recreate two research posters from PolS 357 (International Security Policy,
Iowa State, Fall 2019, Mark Nieman) whose original code was lost. `materials/` (git-ignored)
holds the syllabus and the instructor's papers, fetched from marknieman.net for reference
and ideas. The poster rubric is: research question, literature, theory and hypotheses,
research design and evidence, conclusion and policy implications.

## Build & Test

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# P1 pipeline (run in order; each reads earlier steps' output; about nine minutes)
for s in cyber/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done

# P2 pipeline
for s in economy/scripts/[0-9]*.py; do .venv/bin/python "$s"; done

# Sabotage and trade pipelines
for s in sabotage/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done
for s in trade/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done
for s in drafting/scripts/[0-9]*.py; do .venv/bin/python "$s"; done  # needs the cyber, trade and markets downloads
for s in training/scripts/[0-9]*.py; do .venv/bin/python "$s"; done  # about twenty-five minutes; needs the cyber, economy and trade downloads
for s in tariffs/scripts/[0-9]*.py; do OMP_NUM_THREADS=1 .venv/bin/python "$s"; done  # about half an hour (step 13 reads spreadsheets for fifteen minutes)

# Extension pipeline (needs cyber/data/processed/dcid_v2_normalized.csv from P1 step 01)
for s in cyber/extension/scripts/0*.py; do .venv/bin/python "$s"; done
```

There is no test suite. The check is reproducibility: re-running a pipeline must
leave `artifacts/`, `data/processed/`, `extension/catalog/` and `extension/artifacts/` (under `cyber/`), and `economy/artifacts/` and `economy/data/processed/`, and the same two folders under `sabotage/` and `trade/`,
unchanged apart from float noise (~1e-16) and the timestamp in `mnlogit_summary.txt`.
Snapshot outputs into `.work/` before a run and diff afterwards.

`cyber/extension/data/attack_enterprise.json` (53 MB MITRE ATT&CK enterprise STIX bundle) is
git-ignored. Re-download from
`https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json`;
a newer bundle will change campaign counts.

## Architecture Overview

Layout: `README.md` (for human readers), `cyber/` (P1 and its extension), `economy/` (P2),
nine newer project folders (`sabotage/`, `markets/`, `trade/` and the first part of `drafting/` done, `training/` done, `tariffs/` first test done, `climate/` paused, the rest not started:
`chokepoints/`, `fishing/`; each has a README with its question and
beads id, epic `conflict-zdj`),
`materials/` and `.work/` (git-ignored). Paths below are relative to `cyber/` unless they
start with `economy/`. `origin` is the private Forgejo at `http://git.localhost/pgclark/conflict`.

- `data/raw/` — DCID 2.0 (`dcid_2.0.tab`, CC0); DCID 1.5 and the codebooks are local only. Never edited.
  Also `mid/` (COW MID 5.0 incident files) and `eurepoc/` (EuRepoC v1.3.2, CC BY-NC 4.0:
  credit the source and keep the repo non-commercial).
- `scripts/01..06` — P1: load/normalize → consecutive within-dyad pairs → descriptives →
  permutation null, chi-square, multinomial logit → espionage/coercive split →
  visibility-adjusted share trends. Outputs to `data/processed/` and `artifacts/`.
- `scripts/07..09` — P1 hypothesis tests added Dec 2026: reciprocity (reply vs continuation
  pairs), cross-domain cyber/military pairs using COW MID incident data in `data/raw/mid/`
  (`08` takes about ten minutes), and covert-signaling tests. `10` splits the cross-domain
  test by coercive/espionage and adds dispute-overlap and within-year nulls (three minutes).
  `11` re-runs the P1 tests on EuRepoC; `12` is timing between incidents; `13` is targeting
  (defense industry, military, civilian government).
- `scripts/14..16` — `14` collapses DCID's duplicate same-day records into campaigns and
  reports date precision; `15` is the robustness suite (collapsed campaigns, within-dyad,
  leave-one-dyad-out, by-incident, multiple-test correction); `16` draws the figures.
- `scripts/17` — comparison with Kostyuk and Gartzke (2024): leave-one-dyad-out on the
  90-day cyber/military clustering, and the same question in their directed dyad-year
  design. Both of their papers are in `materials/` and were read in full.
- `scripts/18..20` — `18` tests visibility (speed of attribution) as the reason coercive
  operations are answered more; `19` measures DCID/EuRepoC overlap, repeats the EuRepoC
  tests on 2021-on incidents, and adds a fixed-window reply measure; `20` tests the
  Internet-access argument with `data/raw/worldbank/internet_users_pct.csv`.
- `scripts/21` — reactions outside the dyad (redirected reply, pile-on, attacker moves on);
  null under the within-year shift.
- `scripts/23` — repeats every P1 regression and headline comparison with the year held fixed. Any comparison of kinds of operation must hold the year
  fixed (the mix and the recording of responses both change), and EuRepoC responses are coded per incident: count each incident once, also within dyads.
- `scripts/24..27` — do security companies avoid naming the state behind hackers from their own bloc? `24` fetches report texts (git-ignored, from GitHub only),
  `25` cuts them to excerpts with publishers masked, `26` tests `data/raw/handcoded_vendor_reports/codes.csv` (tracked; coded blind), `27` measures its power.
  Not answerable with these reports: 18 of 366 are on a company's own bloc, so a null there is not evidence of no bias. Do not use that corpus's
  `Threat_country` as what a report says: it is looked up from the group's name.
- `scripts/28` — three checks from the literature reading (design in conflict-7cq.4; re-tests, not in the combined table): H3 holds counting only coercive replies; Kostyuk and Gartzke's independence
  is reproduced on all rival pairs for 2001-2010 and not for 2001-2014. Fetches Thompson and Dreyer's rivalry list from the peacesciencer repository into `data/raw/rivalries/` (git-ignored).
- `notebooks/cyber_conflict.ipynb` — the P1 deliverable: question, literature, theory,
  design, evidence, conclusion. It only reads `artifacts/`; run the scripts first.
- `notebooks/working_log.ipynb` — the chronological record, including the original
  tit-for-tat headline that later sections overturn. Not re-executed; do not treat its
  header or section 7 as current.
- `extension/scripts/01..07` — ingest MITRE and MSTIC actor catalogs → alias-match into
  `catalog/actor_catalog_unified.csv` → campaigns → `catalog/incidents_unified.csv`
  (496 incidents, the primary output) → target coding → visibility/flip analysis.
- `extension/catalog/actor_supplement_fvey_western.csv` — hand-curated, with citations.
  A source file, not a generated one.
- `economy/` — mirrors the P1 layout. `scripts/01..03`: load/normalize COW + Maddison
  (GDP filled between benchmark years, flagged) → war-side table and participant
  event-time panel → first-pass descriptives (only the mobilization outputs are still used).
  `04` core test of GDP and military-spending ratios, oriented by initiator; `05` war
  duration; `06` initiator effects; `07` Fearon framing (regret, costs, predictability,
  pre-war power shifts); `08` GDP after war against pre-war trend with a peacetime placebo;
  `09` figures; `10` describes the wars added after 2003;
  `11` pre-war build-up against peacetime years; `12` energy use as a stand-in for GDP and spending;
  `13` whether a shift in the spending balance before the war predicts the winner; `14`
  economies year by year during a war (winners against losers, Germany in the world wars);
  `15` outside backing (COW alliances in `data/raw/alliances/`, Major Protégé Dataset in
  `data/raw/protege/`); `16` rebuilding after a war (was a state below its pre-war level
  at the peace, and years to regain it; reuses `14`'s level series); `99` collects one test
  per claim from every step and corrects them together (`headline_tests_adjusted.csv`). A new
  analysis step takes the next number below 99; a new headline test goes into `99`. `notebooks/war_economy.ipynb` only reads
  `artifacts/`.
- `methods/` — shared estimators. `partial.py` holds models for records whose zeros may be uncaught acts (Nieman's 2015 probit and 2018 logit; Xiang's 2010 split-population logit);
  `01` reproduces their published results, `02` (run after cyber `22` and sabotage `17`) repeats the trial on more data. On our data they fail a pass mark set beforehand: do not use them
  to say which side a pattern comes from, and run `partial.study`'s simulated trial before applying them to anything new. Set `OMP_NUM_THREADS=1`.
  `03` is a simulated trial of whether several security vendors' reports can tell "did not see it" from "kept quiet" (conflict-1re): comparing which
  vendors name the country among those that published on the same group can; counting who is silent cannot, and a vendor that drops a story entirely looks the same as one that never saw it.
- `sabotage/` — started. `scripts/01_load_leiden.py` loads the Leiden event list
  (`sabotage/data/raw/leiden/`, CC BY 4.0) into `sabotage/data/processed/leiden_events.csv`. Dates there are
  year and month only, and a third of rows are spans of months: never run a day-level
  sequence test on it. `02`-`04` are aid announcements, targeting and timing against aid; `05`
  compares the list's two editions. `sabotage/data/raw/handcoded/` (batches, `flags.csv`, coder notes)
  is a hand-coded source file: day-level dates and official responses per event. `06` merges
  it into `incidents.csv`; day-level tests use rows with `clean` and `discrete` set (43 acts).
  `07` tests how often and how fast acts are answered and whether fewer follow; `08` the
  signal, brinkmanship and face-saving readings; `09` figures; `11` daily series of Chinese pressure (Senkaku vessels 2012 on; Taiwan
  aircraft, whose two reporting eras, split at 5 Aug 2022, are never pooled, and whose dates
  before Sept 2024 can be a day late); `12` whether that pressure rises after listed events
  (`data/raw/triggers/`, a hand-compiled source file; rotation null); `13` China figures; `14` merges
  the lists for seven other senders (`sabotage/data/raw/handcoded_senders/`, a hand-compiled source: per-sender CSVs,
  `flags.csv`, `attribution_source.csv`, blind re-check files) with the Russian acts into `acts_all_senders.csv`;
  `15` tests naming and answering by kind of act, target regime (V-Dem via Our World in Data) and setting, shuffling
  labels within sender; `16` its figures; `18` four checks from the literature reading (design in conflict-zdj.1.22; re-tests, so not in `99`): slower naming by democratic targets holds within setting, the border result weakens when whole states are resampled,
  and after an arrest acts next door rise as much as acts at home fall (nothing significant).
  `19` compares democratic and autocratic senders (design in conflict-9q8): twelve lists, the four newer ones (`france`, `ukraine`, `united_kingdom`, `united_states`; one pass, mostly bare accusations by the state hit)
  enter only here, never steps 14 to 16. It keeps press-only acts, writes `acts_twelve_senders.csv`, and shuffles the regime label across senders (four democracies: the smallest p is 0.004). Only 'democracies later admit more' is shown;
  the host-state pattern (democracies' listed acts are not on democracies' soil) was noticed after the results. Regime is fixed within a sender: never shuffle it within sender. In `acts_all_senders.csv` use rows with `usable` set, one per `unit`
  (382 acts); `named_by_target` is an outcome, and a third state's accusation is never the target's attribution.
  The sender lists are half to two thirds complete: counts are floors, results provisional. `99` all
  headline tests corrected together (a new headline test goes there; a new step takes the next
  number below 99). Only open, redistributable data: `data/raw/comparison/*/` is git-ignored
  until each licence is reviewed, and `data/raw/published_aggregates/` holds figures transcribed
  from published work in place of closed datasets. `notebooks/sabotage.ipynb` only reads
  `artifacts/`; it is built by `.work/tools/nb_sabotage.py`. Scope rule and tiers A-D: see
  the notebook's section 4. `data/raw/comparison/countries.csv` is provisional, from memory.
- `trade/` — `notebooks/trade_influence.ipynb` only reads `artifacts/`; it is built by `.work/tools/nb_trade.py`. `scripts/01` replicates Goldstein, Rivers and Tomz (2007) from the authors' zip in
  `trade/data/raw/grt_io2007/` (git-ignored, no licence); `02` builds `data/processed/influence_panel.csv` (country-year presence and UN
  alignment; China, the US and Russia are not rows); `03` presence against later alignment (Chinese finance is
  capped at the 99th percentile: the Marshall Islands' ship finance otherwise drives the result); `04` and `06`
  Huawei stance and timing (`US_TIE` in `04` is a hand list, because COW alliances end in 2012); `05` Belt and Road
  event studies; `07`-`08` the WTO result extended to 2025 and around accession (`wto_panel.parquet` is git-ignored
  and rebuilt by `07`); `09` Xinjiang statements; `10` figures; `99` headline tests corrected together (a new
  headline test goes there; a new step takes the next number below 99). `trade/data/raw/handcoded_huawei/` is a hand-compiled source file
  (300 decisions; `country_status.csv` is derived from it by `.work/trade_huawei/pass2/derive.py`). Other raw
  downloads are git-ignored with a tracked `SOURCE.txt` each. Fit `PHReg` with `method="bfgs"`: the default fails here.
- `markets/` — `notebooks/prediction_markets.ipynb` only reads `artifacts/`; it is built by `.work/tools/nb_markets.py`. `99` corrects all headline tests together (a new
  headline test goes there; a new step takes the next number below 99). `scripts/01`, `04`, `06`, `11` download from Polymarket,
  Manifold and Opinion. Kalshi was dropped on 2026-12-15 (its terms forbid storing its data): do not add it back; step `02` is unused. Their terms do not allow republishing, so the data and every table with one row per
  contract are git-ignored: the local copies are the only ones behind the results, and a re-run of a download
  step replaces them. The reproducibility check covers `03` (contracts coded by kind), `05` (calibration), `13` to `16`, `18`, `20`, `22`, `23`, `25`, `27`, `28`, `29` and `99`.
  Contracts in one event are not independent: bootstrap or cluster on `event`. Opinion's prices run on after a
  market resolves: cut at `resolved`. `12` fetches the Good Judgment Project archive (CC0, checksummed; large files
  ignored for size); `13` reads its markets and polls on the same questions (`KIND` is a hand coding; market prices always
  refer to option (a), yes); `14` tests market against poll; `15` tests whether likely-looking events are overpriced (simulates
  outcomes from the prices, one draw per event). Use `closed_at`, not the `closed` date, to decide whether a contract was still trading.
  `16` compares the same question on Manifold and Polymarket (`data/raw/handcoded_pairs/`, 115 pairs made by hand, identifiers only) and splits
  the bias by year opened: never compare venues' calibration without holding the year fixed. `17` fetches UCDP
  events and writes `ucdp_theatre_days.csv` (tracked, CC BY 4.0; the raw files are ignored for size); `18` tests learning against a more violent world. `19` downloads who bet what on Manifold (git-ignored; user ids are replaced by running
  numbers, so publish only totals over many traders); `20` follows the same traders and splits the trend by theatre: on Manifold the yearly trend is mostly a
  shift from Ukraine and Gaza to Iran, so hold the theatre fixed as well as the year. `21` streams GDELT and Wikipedia views into
  `coverage_theatre_days.csv` and `attention_theatre_days.csv` (both tracked; about 17 GB read, none kept; GDELT lacks 14 June to 1 July 2025: leave those days empty,
  never zero); `22` tests coverage against the pricing error and the timing of the two. `23` tests war age (its `CONTINUITY` list is hand coded).
  Steps 18 to 23 reuse the same questions: treat any further explanation found in them as a lead to check on new questions.
  `24` fetches two centuries of government bond prices (CC0, checksummed, ignored for size); `25` tests whether they picked the winners of 22 wars and reads `economy/data/processed/`
  (its `bond_wars.csv` copies Correlates of War fields and is git-ignored, as is `27`'s `bond_wars_27.csv`).
  `26` fetches Yale's London prices and US federal debt prices (not redistributable, git-ignored); `27` adds five wars and holds the headline
  version of `25`'s tests; `28` repeats them on `data/raw/handcoded_wars/` (own list, one open source per row) and writes `bond_wars_open.csv`, the
  table by war that may be published. The outbreak result changes with the list of wars: always report both.
  `29` repeats four accuracy tests of `05` and `15` with whole wars (step `18`'s theatres) as the resampling unit (design in conflict-zdj.2.45; six minutes): nothing changes. A re-test, so no row in `99`.
  Follow a bond only against itself, and leave out debt a government had disowned (Soviet Russia from 1918, the People's Republic of China). Only settled
  questions were downloaded, so any comparison across years must use `same_window()` from `15`: otherwise the latest year looks too full of yes.
- `drafting/` — `notebooks/who_fights.ipynb` only reads `artifacts/`; it is built by `.work/tools/nb_drafting.py`. `01` fetches CC0 deposits and V-Dem; `02` replicates two published studies (the legions file gives income and
  population as logarithms already); `03` tests who recruits foreigners to fight (`data/raw/handcoded_policies/` sorts Grasmeder's policies by kind;
  stop at 2019, her 2020 rows list recruiters only); `04` who hires companies (CMAD); `05` Wagner (`data/raw/handcoded_wagner/`; reads UCDP events from
  `markets/data/raw/ucdp/`, and compares hosts with states at war in the same year); `06` tests whether the democracy result is really a safer neighbourhood (needs the CEPII and MID downloads of `trade/` and `cyber/`; design in conflict-ezz.2);
  `07` re-runs the democracy and war results under two blind second coders (`second_coding.csv`; `kinds.csv` stays the main coding); `08` figures;
  `99` corrects the headline tests together (a re-test of a claim does not get its own row). Design fixed in conflict-zdj.5.21.
  Russian regions: `09` fetches documented deaths by region, kind and day (counts only; the source script lists officers by name: never write that part to disk) and official mortality;
  `10` tests them against poverty and ethnicity (83 regions; design in conflict-zdj.5.24; `russia_added_checks.csv` came after the results). `99` corrects these claims
  among themselves in `headline_tests_russia.csv`, apart from the notebook's 25. The Russian notebook is `notebooks/who_fights_for_russia.ipynb`, built by `.work/tools/nb_russia.py`: it covers steps 09 to 29; `24` sets home and foreign recruiting side by side by year
  (description only; both kinds of national total, official and budget, for each year) and `25` draws its figures.
  Foreigners in place of citizens (design in conflict-zdj.5.18): `26` other states with and without a draft, `27` the reported stop-list (the project's country table archived on 17 July 2026 against
  December's; its own date stamp is not reliable; both git-ignored; reads `country_bands.csv`), `28` quarterly timing and scale, `29` figures; seven claims corrected among themselves in `headline_tests_substitution.csv`, none survives. Russia's border records by nationality
  (fedstat.ru 38479) would test the stop-list better but refuse scripts: do not route around it.
  Signing bonuses: `11` fetches two published tables (git-ignored; gogov.ru only from the Internet Archive's copies: its live site runs a robot check); `12` joins them with
  `data/raw/handcoded_bonuses/changes.csv` (own coding, one brief per row) into `russia_bonus_months.csv`, 83 regions by month (git-ignored: it copies the tables). In it `start_unknown`
  marks flat sums whose first month nobody reports; sums between April and October 2026 are the weakest. `13` tests whether payments bring in
  recruits (design and pass mark in conflict-zdj.5.10; deaths of volunteers two to seven months later stand in for signings): not shown. `14` plants known effects to test the method
  and looks for a ceiling (added after results). Never read the null as 'money does not work': regions have quotas, men can sign in any region, and a nationwide rise drops out with the month effects.
  `15` fetches published charts that hold signings by region and `16` reads them (`russia_signings.csv`, git-ignored; dots are matched to regions by population in
  `data/raw/handcoded_signings/`) and tests them against payments (conflict-zdj.5.30): undecided. Deaths follow signings only loosely (rank correlation .26 to .47, below the mark set beforehand),
  so `13`'s null is weak evidence. Kluge's counts are spending over payment: a payment error or a delay shifts the slope by up to .4 either way (`russia_signings_method.csv`). The budget portal cannot be reached: do not route around it.
  `17` describes 164 public figures on signings and targets (`handcoded_signings/figures.csv`, conflict-zdj.5.31): 9 regions have two periods of one kind, below the 15 set for a test, so do not
  report a p-value from it. Vladimir has a press count for every month from May 2023 to August 2024 (`russia_vladimir_months.csv`, conflict-zdj.5.32). Only public sources: Kluge's unpublished series would be request-only data and is ruled out (user, 2026-12-16).
  `18` tests whether volunteers killed got older, against mobilised men (conflict-zdj.5.33; age at death, whole country only: no source gives it by region). They did not on average; the middle
  ages shrank and both ends grew, which was noticed after the results (`russia_age_added_checks.csv`). With 14 quarters use the test on quarterly changes: Newey-West and the bootstrap give too many false alarms
  (`russia_age_trial.csv`). Press claims that the average is near 50 do not match the published counts (42.7 in 2025).
  Foreign recruits (conflict-zdj.5.5): `data/raw/handcoded_foreigners/` holds 163 public counts for 41 countries, a size band for 150 (git-ignored, fetched by `19`: all rights reserved; so is `foreign_countries.csv`), the reported stop-list, and contracts by month for ten countries; `19` counts those out of
  published lists that name men (never write the names), `20` describes. Nearly all come from one Ukrainian government project, a party to the war. Its totals grow mostly because more men are identified (29,000 to 45,959 in a week):
  never read that growth as recruitment, and compare periods only inside one count.
  Countries of origin (design in conflict-zdj.5.19): `21` builds predictors from before the war and never opens the counts; `22` tries out the method on made-up recruits; `23` tests five claims, corrected among themselves in
  `origins_tests.csv`. `bands.py` holds the model for counts known only by range. Countries resemble their neighbours: the ordinary test gives up to 26% false alarms here, so use the p-value against made-up clustered
  variables. Visa-free entry passes but vanishes without Latin America; income (poorer send more) is .016 alone and .065 corrected. Nulls are undecided (power 33 to 75% for the effect set beforehand).
  The country table keeps 260 for Germany, 678 for Yemen and 345 for Serbia throughout: map other sources with `TABLE_CODE` in `03`, and check that every war-year finds a row.
  Do not download the hacked Rosstat death records or script Mediazona's `/api/` (its robots.txt disallows it): use published totals.
- `training/` — `notebooks/training_influence.ipynb` only reads `artifacts/`; it is built by `.work/tools/nb_training.py`. `10` draws the figures; `99` corrects the 43 designed tests together (a new headline test goes there; a new step takes the next number below 99). `01` fetches the US training panel of Joyce, McLauchlin and Seymour (CC0, checksummed, git-ignored); `02` joins it with the Major Protege support score and
  `trade/data/processed/influence_panel.csv` into `provider_panel.csv` (git-ignored: copies the support score); `03` tests whether training and support go with UN voting or with trade (design in conflict-zdj.9.14). `04` separates regime type, UN votes and nearness to a US rival, and tests two shocks (design in conflict-zdj.9.15; about a minute; needs `pyreadr` and the CEPII download of `trade/`). `05` tests whether training rises after a US rival uses force against a state (COW disputes, so it needs `cyber/data/raw/mid/`; `RIVALS` is a hand list with years; about four minutes; design in conflict-zdj.9.16): it does not.
  `06` tests whether closer UN voting follows training, by programme and place of training (IMTAD) and for IMET officers 1970-2009 (design in conflict-zdj.9.6): votes move before training, not after.
  The two files from the Journal of Peace Research's replication page carry no licence: git-ignored, fetched by `01`. For a change over an earlier window, hold the distance at the start of that window fixed, not the current one. `07` fetches four tables from SIPRI's arms transfers database (public download; terms forbid reproduction: git-ignored; kept if already on disk, since SIPRI revises yearly);
  `08` tests whether a supplier's share of arms imports moves after training (design in conflict-zdj.9.7): the US share rises and the Soviet or Russian share falls in the designed test, but `14` shows the result fails a bracket check: not secure. `NAMES` maps SIPRI's country names; non-state recipients (marked `*`) are dropped. `09` tests coups (design in conflict-zdj.9.8; Powell and Thyne's list from the Internet Archive, git-ignored): the IMET result holds within countries but only in the five years after an earlier attempt.
  US law suspends aid after a coup: any within-country test of training and coups must deal with the years after one.
  `11` tests what follows a cut-off of officer training (design in conflict-zdj.9.10; `CUT` is the twelve states of CRS report RL33337): no clear drift, and what there is comes with coups. Single empty years in the IMET file look like gaps: a cut-off needs three.
  `12` fetches US troops abroad and exercises from the troopdata repository (GPL software licence, nothing said on the data: git-ignored, pinned to one commit); `13` sets officers, arms, troops, exercises and pacts side by side
  (designs in conflict-zdj.9.12 and .9.13): none is followed by closer votes; they come together. The Major Protege file's `signal1`..`signal5` are five draws of one score, not separate instruments. `EXERCISE_NAMES` maps the exercise file's country names: check the unmatched list it prints.
  Leave out the states with `NATOAndOthers` set: their training is not reported after 2000. A change over the next five years must hold the starting level fixed: without it, drift back to normal looks like an effect.
  No open training data for China, Russia, France or Britain: NDU's military diplomacy database refuses scripts, Carnegie's police training data is unpublished.
- `tariffs/` — started 2026-12-22 (design and results in conflict-zdj.14). `notebooks/tariffs_online_trade.ipynb` only reads `artifacts/`; it is built by `.work/tools/nb_tariffs.py`. `01` fetches four Eurostat tables
  (CC BY 4.0; kept by checksum because Eurostat revises; the three tables over 10 MB are ignored for size), and four more for the second round; `02` builds `data/processed/price_panel.csv` (30 countries, 17 categories; `HEAVY`, `COMPARISON`, `SERVICES` and the
  mapping of survey questions to categories were fixed before the data were opened: do not change them); `03` tests H1 to H3 and corrects the four together (run with `OMP_NUM_THREADS=1`: twenty seconds, otherwise minutes); `04` figures.
  Second round on information (design in conflict-zdj.14.2): `05` builds `tax_panel.csv` (monthly price change by country and class, and the tax change `s` = change in the price index minus change in the index at constant tax rates;
  its `CLASSES` were fixed beforehand) and `online_use.csv`; `06` tests H4 to H7 (seven minutes: 10,000 shuffles twice) and writes `headline_tests_all.csv`, the eight tests corrected together: report that file, not `headline_tests.csv`; `07` its figure.
  Monthly prices cannot show speed of adjustment (all movement is in the month of the change): test amounts only. Never pool tax rises and cuts. Looking up goods online and buying online correlate .91 across country-years: do not claim to separate them
  across countries. The clustered test gives about 10% false alarms here: report the shuffled p-value beside it. The single date of 1 July 2021 (EU parcel tax) is not a test: four rules changed, no country untreated.
  Third round, UK regions (design in conflict-zdj.14.3): `08` fetches the statistics office's price quotes for October to December 2010-2019 (OGL; 400 MB, ignored for size), regional income, Eurostat's regional survey, and Poland's regional prices
  (its interface locks out anonymous calls after a few dozen: the step stops when told to wait long; conflict-zdj.14.5); `09` builds `uk_region_items.csv` (20 MB, ignored; one row per item, region, year and kind of seller; `UK_HEAVY`, `UK_SERVICES` and the Polish lists
  were fixed beforehand); `10` tests H8 to H10 and writes `headline_tests_combined.csv`, the eleven tests corrected together: report that file; `11` figures. In the quotes a seller code is usually a firm, not one shop, and national-price chains and
  items priced online are not in the file at all. Regional averages of goods differ by no more than chance: always set a spread beside the placebo with regions shuffled (`shops_kind` "all, regions shuffled"). Subtracting within-region variance over
  the number of sellers over-corrects (the same firms are in every region): do not rely on `net`. Twelve regions: shuffle regions or items for p-values.
  Fourth round, before online buying (design in conflict-zdj.14.6): `12` fetches the office's quotes for 1988-1995 (release 007392, OGL; 860 MB, ignored for size; column names are padded with spaces and a missing region is "."); `13` builds `uk_sellers.parquet`
  (ignored; one price per seller, item and year for both eras; fifteen minutes of spreadsheet reading) and gives early items their kind by item number; `14` tests H11 to H13 and writes `headline_tests_fourteen.csv`, the fourteen tests corrected together: report that file
  (3 pass Benjamini-Hochberg, 1 the stricter column; two of the three have signs opposite to their hypotheses); `15` its figure. Measure spread across regions as a multiple of the regions-shuffled spread. Quotes for February 1996 to 2009 are only on the
  National Archives web archive, which refuses scripts, and Davies's joined file is in a Dropbox folder whose robots file disallows it: do not route around either. The eras have different sellers and variety: never compare raw spreads across them.
  Fit regressions with many dummy effects and 30 clusters by partialling the effects out (`fit()` in `03`): statsmodels' clustered errors come out undefined otherwise. The price index on the EU27_2020 base starts in 2003;
  earlier years exist only on the EU15 base. The US was ruled out: BEA regional price parities measure goods prices in 32 areas, apps.bea.gov disallows scripts in `/regional/`, and no open source has online buying by region.
  Do not open the Harvard tariff tracker files before the tariff test of conflict-zdj.14.1 is designed: they are its outcome.
- `climate/` — paused 2026-12-16 (design in conflict-zdj.3). `01` downloads, `02` builds crop weather; `02` has never been run.
- Data rule (user, 2026-12-15): data anyone can fetch may be used even if its terms forbid republishing, but then it
  stays out of git: commit the download script, a `SOURCE.txt` quoting the terms, and derived results only.
  Audited 2026-12-15 for the whole repository (conflict-zdj.12). Correlates of War forbids redistribution: its files and every table
  that copies its rows (`economy/data/processed/` except `gdp.csv`, `cyber/data/processed/cross_domain_events.csv`) are git-ignored;
  `00_download_restricted.py` in `cyber/scripts/` and `economy/scripts/` fetches them by checksum. Never `git add -f` an ignored data file.
- In `war_sides.csv` use the `*_init_logratio` columns (initiator over target). A side's
  total is kept when members with data hold 90% of its CINC.
- `economy/data/raw/wars_extension_2004_2026.csv` is a hand-coded source file (wars since
  2003 on COW's rules, coded 2026-12-13, provisional); step 01 appends it. Wars with
  `ongoing` set have no outcome: `04_core.load()` drops them and every test goes through
  it. NMC is v7.0 (to 2022); a war starting later uses 2022 capabilities.
- COW lists the eventual winner as side 1 in nearly every war, so never model `side 1 wins`
  with an intercept or treat the side label as neutral.

## Conventions & Patterns

- Literature first (user, 2026-12-16): before hypotheses are fixed, review (1) the theory, (2) prior quantitative results on the question, and
  (3) methods papers that bear on the design, starting with Nieman's in `materials/` and then others in the field. Write into the beads issue what each
  predicts or warns of, then fix the hypotheses and tests there before opening outcomes. Every notebook's section 2 covers all three and says for each
  work whether it was read in full, by abstract, or not at all; anything added after results were seen is marked. Earlier notebooks are being
  brought up to this rule: see the epic "Literature and methods compliance" in beads.
- Literature compliance pass of 20-21 December 2026 (epic conflict-ezz): every notebook's section 2 carries read marks (**[full]**, **[part: ...]**, **[abstract]**, **[not read]**; † = found after
  the results). The reading reports are in `.work/lit/` (not tracked). `.work/tools/lit_patch.py` edits notebook cells by heading and `lit_refs.py` holds the reference lines of the methods papers.
  The cyber and war economy notebooks have no builder: edit them with `lit_patch.Notebook` and re-execute.
- Every combined-correction table has a column `p_any_dependence` (Benjamini-Yekutieli, valid however the tests depend on each other) beside the Benjamini-Hochberg value. Report both counts:
  cyber 6 and 4, drafting 4 and 1, war economy 10 and 3, markets 13 and 11, sabotage 10 and 5, trade 10 and 7, training 12 and 5.
- A regression of a change on a treatment with the starting level and unit effects both held fixed must be bracketed (unit effects without the level; the level without unit effects) and repeated
  on non-overlapping windows before its result is stated. Training's arms result fails the bracket (`training/scripts/14_level_bias.py`, nine minutes): call it not secure.
- Scripts locate files relative to `__file__`; no absolute paths. Run them from anywhere.
- Scripts are numbered and run in order; a new step gets the next number.
- Commits correspond to beads issues whenever possible: one commit per issue, with the
  issue id in the message.
- Outputs must be deterministic: seed every RNG (`np.random.default_rng(2026)`,
  `N_PERM = 10_000`) and never let a result depend on `set` iteration order.
- Country codes: ISO-2 in the extension (`ZZ` = unattributed, `TARGET_UNKNOWN` = target
  unparseable); COW numeric codes in DCID-derived P1 tables.
- Figures: `artifacts/fig_*.png`, dpi 150, `bbox_inches='tight'`, one plot per file,
  absolute axis scales (shares on 0–1).
- Known data traps: DCID records one operation several times on the same start date (use
  `dcid_campaigns.csv` for any sequence test); 46% of EuRepoC start dates are 1 January
  (year only; use `date_year_only` to exclude them from sequence tests); EuRepoC rows are
  incident-by-target-country, so count by `incident_id` for attribute tests.
- Permutation nulls for severity shuffle within dyad x side x era. A whole-period shuffle
  overstates matching because a dyad's severity level drifts.
- Findings are stated with their test and p-value; every analysis ends with a caveats list
  covering coverage, coding rule, and unobservables.
- Scratch and snapshots go in `.work/` (git-ignored), not `/tmp`.
- Claude Code's own memory directory stays in use alongside `bd remember`.
