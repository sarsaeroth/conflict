# Who bears the dying?

**Status:** analysis and notebook done for the first part (`notebooks/who_fights.ipynb`, the place to start): who states send instead of their own citizens (foreign recruits, military companies, Wagner). The Russian regional part has its data and first tests (`scripts/09`, `10`; results in `artifacts/russia_*.csv`); signing bonuses are collected by region and month (`scripts/11`, `12`), and tested (`13`, `14`: higher regional payments are not followed by more volunteers dying, so an effect is not shown); signings by region recovered from published charts for 24 to 42 regions (`15`, `16`: still undecided, and deaths prove a loose stand-in for signings); its notebook is not written. Tracked as `conflict-zdj.5`, with mercenaries in `conflict-zdj.13`.

**Results.** Scripts 01-08 and 99; tables in `artifacts/`.
- Democracies start recruiting foreigners to fight far less often than autocracies, not more: 2 of 44 new policies, 1946-2015. This is against the idea that governments answerable to voters use outsiders to spare their own citizens.
- That is not because democracies live in safer places, as Nieman and Gibler (2023) would suggest. With threat from neighbours, wars next door and neighbours' own regimes held fixed, 90% of the difference is left (p = 0.005); comparing only country-years in the same decade, with the same war status and similar threat, it is no smaller (p < 0.001). Our measure of territorial threat does not itself predict recruiting (p = 0.70), against Grasmeder (2021), who measures threat as leaders saw it.
- No sign that democracy's effect changed between 1960 and 2005 (p = 0.71), but the test would catch even a complete switch in 1990 only about half the time.
- Being at war is the strongest predictor. Personal rule, recent coups and population do not stand out for fighters.
- Neither result depends on who sorted the policies. Two more coders, blind to the question and the first codes, agreed with the first on fighters or not for 94% and 89% of the 114 policies (kappa 0.88 and 0.79). Under each coder, the majority, the widest and the narrowest reading, democracies recruit less (b from -3.4 to -3.8, all p < 0.001) and states at war more (b from 2.1 to 2.8, all p < 0.001), also for the coder who was not shown which states were at war. Personal rule among dictatorships moves either side of p = 0.05 with the coding (0.008 to 0.17): treat it as undecided.
- Governments hire military companies at home in bigger wars; regime type does not stand out, also when the countries at war are weighted to stand for all countries (p = 0.96).
- African governments that took in Wagner or the Africa Corps more often had a recent coup attempt (3 of 7 against 3 of 81 country-years; p = 0.012, 0.058 after correction). Deaths of civilians rose after arrival in five of six, but not clearly more than in comparable places.

**Correction, 2026-12-16.** Until this date step 03 looked up Germany's and Yemen's wars under state numbers the country table does not use, so both counted as at peace, and Yemen's 1994 policy was left out. Fixed; no conclusion changed.

**Limits.** Recruiting lists are found by looking, and open states are easier to look into. All three coders of the policies were language models (Claude) working from the same one-line descriptions: they agree on the reading, but no one has checked the descriptions against other sources, and no person has coded them. Only two democratic cases (two to four, depending on the coder), so whether war changes the effect of democracy cannot be judged. The Wagner list is short and some months are approximate.

**General question.** Who bears the costs of war inside a society, and do regimes steer the dying toward those who cost least politically? Russia since 2022 is one case; others have deaths by home place: the United States in Vietnam, Korea and Iraq, Britain in 1914-18, the Soviet Union in Afghanistan, Ukraine since 2022.

**Starting case.** Russian war deaths are documented by name and home region. The headline, that poor and minority regions lose far more men per head, is known. The work here is the analysis: death rates by region against income, ethnicity and distance from Moscow; how the burden moved as recruitment changed from mobilisation to paid contracts to recruitment abroad; whether regional signing bonuses track deaths.

**Data to find or build.** Regional counts from the Mediazona and BBC Russian named list (done: read from the published map, step 09), Rosstat population and income, 2021 census ethnic composition, and signing bonuses by region and date (done: archived public tables joined with 224 changes coded by hand, steps 11 and 12; Kluge's regional budget data is not public as far as found, but his charts and an iStories map give signings for part of the regions, step 16).

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
