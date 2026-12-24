# Tariffs and digital trade

**Status:** first test done on Europe and written up in [`notebooks/tariffs_online_trade.ipynb`](notebooks/tariffs_online_trade.ipynb) (scripts 01-15; built by `.work/tools/nb_tariffs.py`). One of fourteen designed tests survives correction in the direction it predicted. A fourth round on the UK before online buying (1988-1995) was added the same day (`conflict-zdj.14.6`). A third round on regions inside the United Kingdom was added the same day (`conflict-zdj.14.3`); Poland's regional prices are still to be fetched (`conflict-zdj.14.5`). A second round on instant information (seeing prices, apart from buying) was added on 24 December 2026 (`conflict-zdj.14.2`). Tracked as `conflict-zdj.14` (`bd show conflict-zdj.14`).

**First results** (30 European countries, 2004-2019; design fixed in `conflict-zdj.14` before the data were opened)
- Goods that ship (clothes, electronics, furniture) cost nearly the same across countries, so what an income buys of them differs across countries about twice as much as for local services (spread 0.46 against 0.23 in 2019). This is the pattern in the argument, as a level.
- Online buying is not shown to have moved it: price gaps did not close faster where more people bought that kind of good online (p = 0.67), and the pattern was in place in 2004.
- Prices of goods that ship did not come loose from income any further; food prices did (opposite sign to the hypothesis, p = 0.052). Incomes converged, so buying power grew more alike.
- Where more people bought from sellers outside the EU, prices of online-heavy goods fell relative to food (p = 0.047; 0.10 after correction): a hint, not secure.
- Leverage and the motive for tariffs are not tested. The US could not be used: its regional price figures measure goods prices in 32 areas only, and no open source measures online buying by region.

**Second round: instant information** (32 countries, monthly prices 2006-2019; design fixed in `conflict-zdj.14.2` before any pass-through was computed)
- A tax change reaches prices in the month it takes effect and only in part: 30% of a rise within two months (45 rises in 21 countries), close to the published 33%. Monthly prices cannot show speed, only the amount.
- Rises did not pass through more where more people bought that kind of good online (p = 0.56; the test had a one-in-five chance of finding the effect set beforehand). Inside one tax change the sign is the opposite (p = 0.013): a check, kept as a lead.
- Where more people looked up goods online the estimate is positive (p = 0.08) but 0.42 by shuffling countries. Across countries looking and buying cannot be told apart (correlation 0.91).
- Cuts passed through more than rises (p = 0.07), against the published asymmetry; the cuts here are mostly reduced rates on food and books.
- Price gaps did not close where looking-up rose with buying held fixed (p = 0.61).
- Not testable with open data so far: speed within a month, and the EU's parcel tax date of 1 July 2021 (four rules changed that day, no country untreated).

**Third round: regions inside one country** (shop prices of about 500 items in the 12 UK regions, October to December 2010-2019; design fixed in `conflict-zdj.14.3` before any price was analysed)
- Inside the UK, food and goods bought online already differed in price between regions by no more than chance sampling of shops in 2010; only services differ, by about a tenth.
- The spread across regions did not fall faster for goods bought online than for food: the designed test has the opposite sign (p = 0.008) and fails its checks (chains only p = 0.93), and its noise correction over-corrects where national firms are priced in every region.
- Regions with more online buying did not move closer to the national price (p = 0.69).
- For each 1% more regional income, shop prices are 0.35% higher for services, 0.25% for goods bought online and 0.04% for food (online-bought against services: p = 0.15). The kind of good whose price ignores local income is food, sold by national chains.
- The file holds locally collected shop prices only: chains with one national price and items priced online are collected centrally and are not in it.

**Fourth round: before online buying** (the same shop prices for October to December 1988-1995, against 2010-2019; design fixed in `conflict-zdj.14.6` before any early price was analysed)
- Around 1990 prices of goods did differ between UK regions: the spread was 1.33 times chance for goods now bought online (about 6%) and 1.91 for food (about 5%). In 2010-2019 both are at chance (fall for goods bought online: p < 0.001, survives both corrections).
- Food evened out more than goods bought online (p = 0.003, opposite to what online trade would predict).
- Chains' share of sellers rose from about 60% to over 80%, and chains stopped pricing by region (1.16 and 1.48 times chance then, 0.75 now). Independent sellers differ between regions as before.
- No open data for 1996 to 2009: the change cannot be dated, and a part for online buying in those years cannot be ruled out.

**General question.** Does online trade even out prices across places while pulling buying power apart, and is that what tariffs defend against?

**The argument to test.**
1. A buyer in Chicago and a buyer in Macon see the same online listing, so prices of goods that can be shipped should converge, across regions and across borders.
2. Rent and pay stay local. The same good then takes a smaller share of income in a high-wage city, and the producers who are undercut sit in some regions and not others.
3. A state that becomes another's cheap supplier gains leverage over it.
4. Tariffs are the defence, which makes them a tool of competition between states and not only an economic policy.

**Starting case.** The United States let parcels under $800 in without duty, the route by which foreign sellers sold direct to American buyers, and ended that in 2025. A tariff on digital trade at a known date.

**Data.** Eurostat price level indices by category, its survey of online buying and internet use, its monthly consumer prices with and without tax changes, and its regional survey of online buying; the UK Office for National Statistics' price quotes and regional incomes (Open Government Licence v3.0; `data/raw/ons/`, large files ignored for size) (Eurostat: CC BY 4.0; `data/raw/eurostat/`, fetched by step 01 and kept by checksum, since Eurostat revises its tables).

Related: [`trade/`](../trade/) tests whether trade and finance buy political alignment.

Layout follows `cyber/` and `economy/`: `data/raw/` (source files, never edited),
`scripts/` (numbered, run in order), `data/processed/` and `artifacts/` (generated),
`notebooks/`.
