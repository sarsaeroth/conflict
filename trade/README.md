# Great-power influence over regional markets (WTO, Belt and Road, Huawei)

**Status:** analysis and notebook complete (`notebooks/trade_influence.ipynb`); follow-up questions are open. Research questions and data tasks are child issues. Tracked as `conflict-zdj.10` (`bd show conflict-zdj.10`).

**General question.** How do great powers reshape the markets of a region, and does economic presence turn into political alignment? The WTO is one instrument (rules and membership, led by the United States); Chinese lending and construction under the Belt and Road, and telecom contracts such as Huawei's, are others. The WTO questions already filed are the baseline case.

**Starting case.** Goldstein, Rivers and Tomz (2007) find that GATT and WTO participation raised trade. Extend their data past its end date and separate the effect of joining from the fact that states which already traded heavily were the ones that joined.

**Data to find or build.** The Goldstein, Rivers and Tomz replication data; a gravity dataset with bilateral trade and GATT and WTO status through the 2020s; accession and application dates.

**Steps.** `01` replicate Goldstein, Rivers and Tomz (2007) from their archive (27 of 27 coefficients match);
`02` build a country-year panel of presence (trade shares with China, the US and Russia; Chinese finance; the FBIC
index) and alignment (UN voting); `03` does presence predict later alignment, and the reverse; `04` who restricted
Huawei by 2021; `05` what changes after a state joins the Belt and Road (pooled and stacked event studies);
`06` how soon states restrict Huawei (Cox model, with a strict reading that ignores unused powers); `07` the
WTO result extended to 2025 on CEPII gravity data and IMF trade data; `08` trade before and after a pair of
states both become members; `09` who signed the statements for and against China on Xinjiang; `10` figures; `99` all headline tests corrected
together (10 of 28 survive). Run them in order: `for s in trade/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done`.

**Data.** Every source has a folder under `data/raw/` with a `SOURCE.txt`; most downloads are git-ignored and
re-fetched from the address given there. `data/raw/handcoded_huawei/` is our own compilation (300 dated decisions
on Huawei and ZTE by 104 states and the EU, a source on every row, with `country_status.csv` derived from it and
`unverified_leads.csv` for what could not be confirmed). Only openly downloadable data is used; where no dataset
exists, one is compiled from public sources.

**Findings so far** (tests and caveats in each script's output): GATT/WTO participation raised trade in the
original period, and the gain shrinks by round; after 1995, trade between new joint members is no higher for five
years and 17% higher after that (p<0.001), with a lead-up (p=0.009) that argues against a causal reading. Chinese
finance does not predict later trade shares or UN voting once the Marshall Islands outlier is capped. After
joining the Belt and Road, imports from China rise by 1.0 to 1.5 points of total imports (p=0.003 pooled, 0.002 stacked) and Chinese finance falls.
Restricting Huawei follows UN voting distance from the US (p<0.001), income and a US security tie (p=0.047), not
China's share of trade (p=0.66). Support for China on Xinjiang follows prior voting alignment and income, not
finance (p=0.17).

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
