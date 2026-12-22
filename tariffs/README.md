# Tariffs and digital trade

**Status:** first test done on Europe and written up in [`notebooks/tariffs_online_trade.ipynb`](notebooks/tariffs_online_trade.ipynb) (scripts 01-04; built by `.work/tools/nb_tariffs.py`). None of four designed tests survives correction. The tariff test itself is the next step (`conflict-zdj.14.1`). Tracked as `conflict-zdj.14` (`bd show conflict-zdj.14`).

**First results** (30 European countries, 2004-2019; design fixed in `conflict-zdj.14` before the data were opened)
- Goods that ship (clothes, electronics, furniture) cost nearly the same across countries, so what an income buys of them differs across countries about twice as much as for local services (spread 0.46 against 0.23 in 2019). This is the pattern in the argument, as a level.
- Online buying is not shown to have moved it: price gaps did not close faster where more people bought that kind of good online (p = 0.67), and the pattern was in place in 2004.
- Prices of goods that ship did not come loose from income any further; food prices did (opposite sign to the hypothesis, p = 0.052). Incomes converged, so buying power grew more alike.
- Where more people bought from sellers outside the EU, prices of online-heavy goods fell relative to food (p = 0.047; 0.10 after correction): a hint, not secure.
- Leverage and the motive for tariffs are not tested. The US could not be used: its regional price figures measure goods prices in 32 areas only, and no open source measures online buying by region.

**General question.** Does online trade even out prices across places while pulling buying power apart, and is that what tariffs defend against?

**The argument to test.**
1. A buyer in Chicago and a buyer in Macon see the same online listing, so prices of goods that can be shipped should converge, across regions and across borders.
2. Rent and pay stay local. The same good then takes a smaller share of income in a high-wage city, and the producers who are undercut sit in some regions and not others.
3. A state that becomes another's cheap supplier gains leverage over it.
4. Tariffs are the defence, which makes them a tool of competition between states and not only an economic policy.

**Starting case.** The United States let parcels under $800 in without duty, the route by which foreign sellers sold direct to American buyers, and ended that in 2025. A tariff on digital trade at a known date.

**Data.** Eurostat price level indices by category and its survey of online buying (CC BY 4.0; `data/raw/eurostat/`, fetched by step 01 and kept by checksum, since Eurostat revises its tables).

Related: [`trade/`](../trade/) tests whether trade and finance buy political alignment.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/`.
