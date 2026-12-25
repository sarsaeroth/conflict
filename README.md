# Conflict

Seven quantitative analyses of interstate conflict and influence. The first two recreate term
projects from PolS 357 (International Security Policy, Iowa State University, Fall 2019) whose
original code was lost, and then go further than the originals did. The other five are new. This
is a hobby project, not a publication.

| Folder | Question | Read this |
|---|---|---|
| [`cyber/`](cyber/) | When one state conducts a cyber operation against another, what does the target do next? | [`cyber/notebooks/cyber_conflict.ipynb`](cyber/notebooks/cyber_conflict.ipynb) |
| [`economy/`](economy/) | Does the materially stronger side win interstate wars? | [`economy/notebooks/war_economy.ipynb`](economy/notebooks/war_economy.ipynb) |
| [`sabotage/`](sabotage/) | Are deniable operations below the threshold of war signals, are they answered, and does answering buy quiet? | [`sabotage/notebooks/sabotage.ipynb`](sabotage/notebooks/sabotage.ipynb) |
| [`trade/`](trade/) | How do great powers reshape other states' markets, and does economic presence become political alignment? | [`trade/notebooks/trade_influence.ipynb`](trade/notebooks/trade_influence.ipynb) |
| [`markets/`](markets/) | Can prediction markets forecast conflict, and where do they go wrong? | [`markets/notebooks/prediction_markets.ipynb`](markets/notebooks/prediction_markets.ipynb) |
| [`drafting/`](drafting/) | Whom do governments send to fight instead of their own citizens, and which governments do it? | [`who_fights.ipynb`](drafting/notebooks/who_fights.ipynb) and [`who_fights_for_russia.ipynb`](drafting/notebooks/who_fights_for_russia.ipynb) |
| [`training/`](training/) | Does military training buy influence: whom does the United States train, and what follows? | [`training/notebooks/training_influence.ipynb`](training/notebooks/training_influence.ipynb) |

Only openly downloadable data is used. Where no dataset existed, one was compiled from public
sources with a source on every row.

## Cyber conflict

The original project claimed that states answer cyber operations in kind: the severity of
one incident predicts the severity of the next. Rebuilt and checked against a second
dataset, that claim does not hold. What does:

- **The severity of the next incident is unpredictable.** The apparent tit-for-tat pattern
  comes from single operations recorded several times in the data.
- **Operations meant to be noticed are answered more, in one dataset of the two.** In the
  Dyadic Cyber Incident Dataset, disruptive and destructive operations draw a reply about
  twice as often as espionage. The European repository leans the same way but does not
  confirm it once incidents from the same year are compared. How severe they are makes no
  difference.
- **Those same operations cluster with military action; espionage does not.** 38% of
  coercive cyber operations are followed within 90 days by a military action from the
  target, against 23% expected by chance.
- **Defense contractors are targeted to be read, not to be hurt**, though that gap is only
  suggestive.

Data: the Dyadic Cyber Incident Dataset 2.0, the European Repository of Cyber Incidents
1.3, Correlates of War militarized-dispute incidents, and World Bank Internet-use figures. `cyber/extension/` holds an
earlier hand-built supplement to the first of these (see its own README).

## War economy

The original project asked how the ratio of GDP and the ratio of military spending between
two sides affect who wins an interstate war. On 96 finished wars from 1823 to 2020:

- **The stronger side usually wins, but not by much.** The side with more military spending
  won 72% of decided wars and the side with more GDP 66%. The size of the economy
  predicts the winner; the share of it spent on the military does not.
- **Material strength decides short wars, not long ones.** Two wars in three end within a
  year. In those the stronger side won seven or eight times in ten; in longer wars, about
  half.
- **Starting a war has paid less over time.** Initiators won 76% of 19th-century wars and
  36% of wars since 1945.
- **In hindsight, close to half of initiators should not have attacked**, and most losers
  on either side were visibly the weaker party beforehand.
- **The typical war leaves little mark on GDP.** Losers end about 6% below their pre-war
  path; winners are indistinguishable from peacetime.
- **Three wars since 2003 meet the same definition.** The Correlates of War list ends in
  2003; it is extended here by hand to December 2026. Nagorno-Karabakh (2020) fits every
  pattern above. Russia–Ukraine and the 2026 war with Iran, both unfinished and in no
  test, were started by the far stronger side and have outlasted the period in which
  strength has decided wars.
- **A build-up before a war is barely visible and does not predict the winner.** Initiators'
  spending rises slightly faster than peacetime states' in the years before; as a warning
  sign it is no better than the base rate. A late gain in the spending balance did not
  help the side that made it, and a ten-year stock of spending cannot be told apart from
  the last budget.
- **War slows growth in its first two years, then stops doing so.** GDP rises on both
  sides through a long war until the loser's collapses at the end. The winners' far
  greater mobilization in long wars is a fact about the two world wars, not a general one.
- **Outside backing points the expected way and proves nothing.** Targets with a major
  power's defense pact lost less often (47% against 71%), on 15 cases.
- **Most states come out of a war no smaller than they went in; those cut down take
  years to rearm.** Losers end a war below their pre-war military spending nearly twice
  as often as winners (40% against 23%). Economies cut down by a war are back in about
  four years, military budgets in about nine.
- **Energy use can stand in for GDP** when comparing two sides (it adds twelve wars and
  changes nothing), but not for changes in spending over time.

Most of these results are near the conventional threshold of significance. Corrected
together, 10 of 34 headline tests survive (3 under the strictest correction, which assumes nothing about how the tests depend on each other); the notebook says which.

Data: Correlates of War Inter-State War 4.0 and National Material Capabilities 7.0, and the
Maddison Project Database 2023, Correlates of War Formal Alliances 4.1, and the Major
Protégé Dataset 1.1 (McManus and Nieman 2019). Wars since 2003 are hand-coded and provisional
(`economy/data/raw/wars_extension_2004_2026.csv`, with a source note on every row).

## Sabotage

Russia's deniable operations in Europe, 2022-2025, from the Leiden list re-coded by hand to the day
with the official response to each; China's daily pressure on Taiwan and Japan as a first comparison;
and lists of acts by seven other senders (Iran, Israel, China, Pakistan, North Korea, Belarus, India)
compiled for this project.

- **The best public list is weaker than it looks.** A third of its rows are doubtful or duplicated,
  and its latest year is about half complete.
- **Targets look chosen for size and position, not for what they just did.** Operations rise with
  the size of a state's economy and are three times as frequent in states bordering Russia or
  Belarus. They do not follow a state's announcements of military aid to Ukraine.
- **The answer is policing, not statecraft.** Arrests followed a third of events; a step aimed at
  Russia itself followed one in six. Nothing shows that answering reduces later acts.
- **China is selective.** Its aircraft near Taiwan increase after a Taiwanese president transits
  the United States and after foreign warships pass through the strait, not after arms sales.
- **Across eight senders the kind of act decides the answer, and the kind of target does not**
  (382 acts, provisional lists). Preparation caught before use brings arrests and seldom a step
  against the sender; interference brings almost no arrests. Democratic and autocratic targets name,
  arrest and answer at the same rates, and democracies are slower to name the sender.

- **Democracies and autocracies do not differ in how violent their deniable acts are, or in how often they are
  blamed or their agents arrested** (twelve senders, four of them democracies; p=0.50, 0.58, 0.70). Democracies
  later admitted 8% of their acts and no autocracy admitted any (p=0.003). Noticed afterwards, so only a lead: the
  democracies' listed acts are almost never on another democracy's soil, so their accusers are hostile governments.

10 of 41 headline tests survive correction for multiple testing (5 under the strictest correction). The sender lists are half to two
thirds complete by their coders' estimates, so counts are floors.

## Trade

Two instruments of influence over other states' markets, rules (the GATT and WTO) and money (Chinese
finance, the Belt and Road, Huawei), and the question behind both: does presence buy alignment?

- **The classic result on rules replicates exactly, and it fades.** All 27 published coefficients of
  Goldstein, Rivers and Tomz (2007) are reproduced; in their own estimates the gain from taking part
  in the GATT falls from 136% in its first years to 10% in 1994-2004.
- **Since 1995, joining the WTO is followed by more trade only after five years** (+17%, p<0.001),
  and trade was already moving before accession, which warns against reading it as an effect.
- **Chinese finance does not redirect trade or votes.** Joining the Belt and Road is followed by a
  small rise in imports from China and no change in UN voting.
- **Presence is not shown to buy alignment.** States that signed for China on Xinjiang were those already
  voting with it, and poorer ones; finance and trade add nothing once those are known.
- **Security alignment decides the Huawei question; trade with China does not.** On a list of 300
  dated decisions by 104 states compiled for this project, restriction follows UN voting distance
  from the United States (p<0.001) and income, not China's share of a state's trade (p=0.66).

10 of 28 headline tests survive correction (7 under the strictest one); none is a test of money or trade buying alignment.

## Markets

Prices on thousands of contracts about strikes, invasions, territory and truces, from a real-money
site (Polymarket), a play-money site (Manifold) and a research tournament (2011-2015).

- **Conflict prices carry real information.** On Polymarket they averaged 28% and 29% came true, and
  their error is nearly a third lower than a base rate's. Superforecasters still beat markets.
- **Play money prices the same question like real money** (difference 0.2 points, p=0.82).
- **The crowd expected too much to happen, until 2025.** Both sites overpriced conflict questions
  opened in 2024 by about ten points. That error has since shrunk.
- **Why is not known.** More violence, new traders, learning, news coverage and the age of the war
  were each tested and none is supported. Manifold overpriced Ukraine and Gaza and not Iran, which
  is a lead and not a finding.
- **Bond markets gave no reliable sign of who would win.** In 27 wars from 1846 to 1956, the side whose
  bonds held up better at the outbreak won 13 of 25 times. With dates and winners from open sources it
  is 16 of 22, so the answer depends on how the wars are coded.

13 of 36 headline tests survive correction (11 under the strictest one); they describe the prices and do not explain the error.

## Drafting

Who fights instead of citizens: foreigners recruited to fight (114 policies since 1945), military
companies and mercenaries (72 countries at war, 1980-2016), and Wagner in Africa.

- **Democracies start recruiting foreigners to fight far less often than autocracies** (2 of 44 new
  policies, 1946-2015), against the idea that leaders who answer to voters send outsiders to spare
  their own citizens.
- **Safer surroundings do not explain it.** With threat from neighbours, wars next door and
  neighbours' regimes held fixed, 90% of the difference is left (p=0.005).
- **War is what goes with it most strongly**, with odds about 13 times higher (p<0.001). Both results
  hold under two further blind codings of the policies.
- **Military companies are a different tool.** Regime type does not stand out; a large war at home or
  troops in a war elsewhere does.
- **Wagner's African hosts more often had a recent coup attempt** (3 of 7 against 3 of 81), which does
  not survive correction (p=0.058).

4 of 25 headline tests survive correction (1 under the strictest one). With two democratic cases, whether democracy matters more
during a war cannot be judged.

A second notebook asks **who fights for Russia**: 291,929 documented deaths by region, payments for
signing up in 83 regions by month, and foreign recruits from 151 countries.

- **Moscow and St Petersburg are spared**: their men die at about a sixth of the rate that the cities'
  wealth and ethnic make-up predict (p=0.001). Of 13 tests inside Russia only this one survives correction.
- **Poor regions probably lose more men** (p=0.057). At equal poverty, regions with more ethnic
  minorities do not.
- **Higher payments were not followed by more volunteers dying**, which is weak evidence: regions
  recruit to quotas, and deaths are a loose measure of signing.
- **Foreigners add to Russian recruits and do not replace them**: about 2 in 100 contracts in 2024, 5 to
  7 in 2026, most from the former Soviet Union. Poorer countries seem to send more (p=0.016; 0.065 after
  correction). The counts come from Ukraine, a party to the war.
- **No sign that foreigners stand in for citizens.** Other states at war started recruiting foreign
  fighters more often when they had a draft (p=0.024; 0.16 after correction), and in Russia the one
  nationality with a long dated record did not rise when signings at home fell.
- **Recruiting grew less in countries on a reported stop-list** in 2026: 1 of 32 moved up a size range,
  against 4.4 expected (p=0.047; 0.16 after correction).

## Training

Great powers train other states' soldiers, and the usual case for it is influence. For the United States,
which is the only provider with open data:

- **It trains states that already vote with it, not states that trade with it** (p=0.007 for votes,
  p=0.10 for trade). Russian support goes with both; Chinese support with neither clearly.
- **Voting with the US is mostly regime type, partly nearness to a US rival.** With votes held fixed,
  neither predicts training.
- **Training does not rise after a rival attacks.** Ukraine and Georgia are two cases, not a pattern
  (64 states attacked since 1970, p=0.35).
- **Votes move toward the US before training, not after**, whatever the programme and wherever it is held.
- **Arms purchases may follow, but the result is not secure.** In the designed test, more officer
  training is followed by a US share of arms imports 4.4 points higher and a Soviet or Russian share
  4.0 points lower (both p<0.001). A later check shows the result appears only when a country's usual
  level and its current level are both held fixed; it fails one of four checks set beforehand.
- **Coups.** A published link between officer training and coup attempts holds within countries
  (p=0.005), but comes from the years just after an earlier attempt.

- **Cutting training off.** When the US ended officer training for twelve Latin American states in 2003,
  their votes and arms purchases moved no differently from their neighbours' (p=0.10 to 0.52; twelve
  states, so only large effects would show). The small drift after cut-offs in general comes with coups.
- **Other instruments.** Arms, troops, exercises and defence pacts are no more followed by closer
  voting than training is. They come as a package, and US officer training falls as Moscow's share
  of a state's arms rises (p<0.001).

Twelve of 43 designed tests survive the usual correction, five the strictest one. Three central papers could be read only by abstract.

## Tariffs and online trade

Does online trade even out prices while buying power pulls apart, and is that what tariffs defend
against? A first test on 30 European countries, 2004 to 2019
([`tariffs/notebooks/tariffs_online_trade.ipynb`](tariffs/notebooks/tariffs_online_trade.ipynb)).

- **Goods that ship cost nearly the same everywhere**, so what an income buys of them differs across
  countries about twice as much as for local services.
- **Online buying is not shown to be the cause.** Price gaps did not close faster where more people
  bought that kind of good online (p=0.67), and the pattern was already there in 2004.
- **The trend ran the other way.** Incomes converged, so buying power grew more alike.
- **A hint on foreign sellers** (prices of online-heavy goods fell where more people bought from outside
  the EU, p=0.047) does not survive correction.

A second round asks whether the instant information of online markets matters, apart from buying:

- **A tax change reaches prices in the month it takes effect, and only in part**: 30% of a rise within
  two months, across 45 rises in 21 countries.
- **Online buying and looking-up are not shown to change how much** (p=0.56 and p=0.08; the second is
  0.42 under a stricter check). Monthly prices cannot show speed.
- **Looking apart from buying is not shown to close price gaps** (p=0.61).

A third round goes inside one country: shop prices of the same items in the 12 regions of the UK, 2010 to 2019.

- **Goods already cost the same in every region in 2010**: food and goods bought online differ between
  regions by no more than chance; only services differ.
- **Nothing is shown to move with online buying** (p=0.69), and the spread did not fall faster for goods
  bought online than for food.
- **The good whose price ignores local income is food**, sold by national chains (0.04% for each 1% of
  income, against 0.25% for goods bought online and 0.35% for services).

A fourth round goes back before online buying, to the same shop prices in 1988 to 1995.

- **Around 1990 goods did cost different amounts in different regions** (about 6% for goods now bought
  online, 5% for food); by 2010 they did not (p<0.001).
- **Food evened out most, and the change is inside chains**, whose share of sellers rose from about 60% to
  over 80%. Independent shops still price locally. One price across the UK is the work of national
  retailers; the years 1996 to 2009 have no open data.

One of fourteen designed tests survives correction in the direction it predicted. Leverage and the motive for tariffs are not tested yet;
the United States could not be used, because its regional price figures measure goods prices in 32 areas only.
Data: Eurostat (CC BY 4.0); UK Office for National Statistics (Open Government Licence v3.0).

## Planned

Three further projects have a folder and a statement of their question, and no analysis yet:
`climate/` (climate shocks, food scarcity and
political change), `chokepoints/` (closed
straits and outside pressure to end wars) and `fishing/` (El Niño and fishing disputes).

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

for s in cyber/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done   # about nine minutes
for s in economy/scripts/[0-9]*.py; do .venv/bin/python "$s"; done
for s in sabotage/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done
for s in trade/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done
for s in drafting/scripts/[0-9]*.py; do .venv/bin/python "$s"; done   # uses files fetched for cyber/, trade/ and markets/
for s in training/scripts/[0-9]*.py; do .venv/bin/python "$s"; done   # about fifteen minutes; uses files fetched for cyber/, economy/ and trade/
```

Each folder has the same layout: `data/raw/` (source files, never edited), `scripts/`
(numbered, run in order), `data/processed/` and `artifacts/` (generated tables and
figures), and `notebooks/` (the write-up, which reads the generated files). Re-running the
scripts reproduces every table and figure.

Some steps need files that are not in the repository, because their publishers let anyone download
them but do not let others pass them on. In `cyber/` and `economy/` the first step
(`00_download_restricted.py`) fetches them from the publishers and checks they match the copies used
here. In `drafting/` and `training/` the first step downloads everything that is its own (in `training/`, steps 07 and 12 as well). In `trade/`, `sabotage/` (the Kiel aid tracker) and `markets/`, each folder under
`data/raw/` has a `SOURCE.txt` with the address to fetch from and the terms. `markets/` is the one
exception to reproducing every number: its prices are fetched live from the sites, so a new download gives
slightly different counts. Its notebook opens without them, because it only reads the tables in `artifacts/`.

`cyber/notebooks/working_log.ipynb` is the step-by-step record of how the cyber analysis
developed, including the original headline and the tests that overturned it.

## Data credits and licence

- **DCID 2.0**: Maness, Valeriano, Hedgecock, Macias and Jensen, Dyadic Cyber Incident and
  Campaign Dataset (Harvard Dataverse, doi:10.7910/DVN/CQOMYV, CC0).
- **EuRepoC**: European Repository of Cyber Incidents, Global Dataset v1.3,
  <https://doi.org/10.5281/zenodo.14965395>, licensed CC BY-NC 4.0. Because of that licence
  this repository is for non-commercial use.
- **Correlates of War**: Militarized Interstate Disputes 5.0, Inter-State War Data 4.0,
  National Material Capabilities 7.0, Formal Alliances 4.1. Not included here: the project's terms
  do not allow passing the data on.
- **Major-Protege Support Signaled Dataset 1.1**, from marknieman.net. Not included here.
- **Maddison Project Database 2023**: Bolt and van Zanden (CC BY 4.0).
- **Price indices**: UK Office for National Statistics long-run Retail Prices Index (Open
  Government Licence); Federal Reserve Bank of Minneapolis Consumer Price Index 1800-.
- **World Bank**: Individuals using the Internet (% of population), indicator
  IT.NET.USER.ZS, licensed CC BY 4.0.
- **Markets**: Good Judgment Project (Harvard Dataverse, doi:10.7910/DVN/BPCDH5, CC0); Binance Vision
  (CC BY-NC-SA 4.0; those files stay under that licence); The Migrants' Files (CC BY); parallel exchange rates
  for Iraq (Hussein 2026, CC BY 4.0), Libya and Iran (MIT); conflict events from the Uppsala Conflict Data
  Program (Sundberg and Melander 2013, GED 26.1 and 2026 candidate files, CC BY 4.0); news coverage from the
  GDELT Project (<https://www.gdeltproject.org/>); Wikipedia page views (Wikimedia, CC0); sovereign bond prices
  (Meyer, Reinhart and Trebesch 2022, Harvard Dataverse, doi:10.7910/DVN/RTCS2B, CC0); Investor's Monthly Manual
  (International Center for Finance, Yale School of Management); US federal debt prices (Hall, Payne and Sargent 2018). Prices and bets from
  Polymarket and Manifold are not included here: their terms do not allow passing them on.
- **MITRE ATT&CK** and the Microsoft threat-actor naming catalog, used by `cyber/extension/`.
- **Sabotage**: Schuurman, *Russian Operations Against Europe Dataset* (Harvard Dataverse,
  doi:10.7910/DVN/TQ0FMQ, CC BY 4.0); Kiel Institute, Ukraine Support Tracker; Japan Coast Guard
  monthly reports; Taiwan Ministry of National Defense daily reports via Chen (Harvard Dataverse,
  doi:10.7910/DVN/3HNOBO, CC0) and Median Monitor (Taiwan Open Government Data Licence); V-Dem
  electoral democracy index via Our World in Data (CC BY 4.0).
- **Trade**: Goldstein, Rivers and Tomz (2007) replication archive; CEPII Gravity database (Conte,
  Cotterlaz and Mayer 2022, Etalab Open Licence 2.0); IMF trade statistics via Our World in Data;
  Harvard Growth Lab, Atlas of Economic Complexity (CC0); AidData, China's Global Loans and Grants
  1.0 (ODC-By 1.0); UN General Assembly ideal points (Bailey, Strezhnev and Voeten; CC0); Nedopil
  (2025), Countries of the Belt and Road Initiative; Christie, Jakobsen and Jakobsen (2024, CC BY
  4.0); World Bank (CC BY 4.0).
- **Drafting**: Grasmeder (2021, doi:10.7910/DVN/U8GLNS, CC0); Mehrl and Escribà-Folch (2024,
  doi:10.7910/DVN/1SQ044, CC0); Gentil-Fernandes, Morrison and Otto (2024, doi:10.7910/DVN/RDRPC0, CC0), with
  the UCDP/PRIO Armed Conflict Dataset 22.1 (CC BY 4.0); Commercial Military Actor Database (Petersohn et al.
  2022, doi:10.7910/DVN/TOFZ09, CC0); V-Dem v16 (CC BY-SA 4.0). Fetched by script, not included here.
  For Russia: Mediazona, BBC Russian Service and volunteers, losses by region (CC BY-SA 4.0); Bessudnov (2023) and
  Kobak and others (2025), replication files (no licence stated); Conflict Intelligence Team briefs; Janis Kluge and
  iStories on signings; Ukraine's "I Want to Live" project on foreign recruits; UN International Migrant Stock 2024
  (CC BY 3.0 IGO); World Bank (CC BY 4.0); Maddison Project 2023 (CC BY 4.0).
- **Training**: Joyce, McLauchlin and Seymour (2024, doi:10.7910/DVN/CKP2NI, CC0); replication files of McLauchlin,
  Seymour and Boulanger Martel (2022) and of Savage and Caverley (2017), from the Journal of Peace Research's
  replication page; SIPRI Arms Transfers Database (c) SIPRI; Powell and Thyne's coup list; US troop deployments and multinational exercises from Allen, Flynn and Martinez Machain's troopdata repository. Fetched by script,
  not included here.
- **Compiled for this project** from public sources, with a source on every row: the day-level
  coding of the Leiden list (`sabotage/data/raw/handcoded/`), lists of deniable acts by seven other
  senders (`sabotage/data/raw/handcoded_senders/`), events that might trigger Chinese pressure
  (`sabotage/data/raw/triggers/`), and decisions on Huawei and ZTE (`trade/data/raw/handcoded_huawei/`).

Each data folder has a `SOURCE.txt` giving where its files came from and under what terms.
