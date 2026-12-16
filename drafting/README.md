# Who bears the dying?

**Status:** started. First part done: who states send instead of their own citizens (foreign recruits, military companies, Wagner). The Russian regional part is not started. Tracked as `conflict-zdj.5`, with mercenaries in `conflict-zdj.13`.

**First results (provisional, no notebook yet).** Scripts 01-05 and 99; tables in `artifacts/`.
- Democracies start recruiting foreigners to fight far less often than autocracies, not more: 2 of 43 new policies, 1946-2015. This is against the idea that governments answerable to voters use outsiders to spare their own citizens.
- Being at war is the strongest predictor. Personal rule, recent coups and population do not stand out for fighters.
- Governments hire military companies at home in bigger wars; regime type does not matter.
- African governments that took in Wagner or the Africa Corps more often had a recent coup attempt (3 of 7 against 3 of 81 country-years; p = 0.012, 0.053 after correction). Deaths of civilians rose after arrival in five of six, but not clearly more than in comparable places.

**Limits.** Recruiting lists are found by looking, and open states are easier to look into. The kind of each policy was coded by one person from one-line descriptions. Only two democratic cases, so whether war changes the effect of democracy cannot be judged. The Wagner list is short and some months are approximate.

**General question.** Who bears the costs of war inside a society, and do regimes steer the dying toward those who cost least politically? Russia since 2022 is one case; others have deaths by home place: the United States in Vietnam, Korea and Iraq, Britain in 1914-18, the Soviet Union in Afghanistan, Ukraine since 2022.

**Starting case.** Russian war deaths are documented by name and home region. The headline, that poor and minority regions lose far more men per head, is known. The work here is the analysis: death rates by region against income, ethnicity and distance from Moscow; how the burden moved as recruitment changed from mobilisation to paid contracts to recruitment abroad; whether regional signing bonuses track deaths.

**Data to find or build.** Regional counts from the Mediazona and BBC Russian named list (no bulk download found), Rosstat population and income, 2021 census ethnic composition, and signing bonuses by region and date (Kluge's regional budget data is not public as far as found; press compilations exist).

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/` (the write-up, which only reads `artifacts/`).
