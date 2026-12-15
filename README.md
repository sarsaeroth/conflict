# Conflict

Two quantitative analyses of interstate conflict. Both recreate term projects from
PolS 357 (International Security Policy, Iowa State University, Fall 2019) whose original
code was lost, and then go further than the originals did. This is a hobby project, not a
publication.

| Folder | Question | Read this |
|---|---|---|
| [`cyber/`](cyber/) | When one state conducts a cyber operation against another, what does the target do next? | [`cyber/notebooks/cyber_conflict.ipynb`](cyber/notebooks/cyber_conflict.ipynb) |
| [`economy/`](economy/) | Does the materially stronger side win interstate wars? | [`economy/notebooks/war_economy.ipynb`](economy/notebooks/war_economy.ipynb) |

## Cyber conflict

The original project claimed that states answer cyber operations in kind: the severity of
one incident predicts the severity of the next. Rebuilt and checked against a second
dataset, that claim does not hold. What does:

- **The severity of the next incident is unpredictable.** The apparent tit-for-tat pattern
  comes from single operations recorded several times in the data.
- **Operations meant to be noticed are the ones that get answered.** Disruptive and
  destructive operations draw a reply or a political response more often than espionage,
  by a factor of about two on most measures, and only partly because they are noticed
  sooner. How severe they are makes no difference.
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
together, 10 of 34 headline tests survive; the notebook says which.

Data: Correlates of War Inter-State War 4.0 and National Material Capabilities 7.0, and the
Maddison Project Database 2023, Correlates of War Formal Alliances 4.1, and the Major
Protégé Dataset 1.1 (McManus and Nieman 2019). Wars since 2003 are hand-coded and provisional
(`economy/data/raw/wars_extension_2004_2026.csv`, with a source note on every row).

## Planned

**Sabotage** (`sabotage/notebooks/sabotage.ipynb`): are deniable operations below the threshold of war signals, are they
answered, and does answering buy quiet? Russia in Europe, 2022-2025, from the Leiden list re-coded by hand to the day.
A third of the list is doubtful or duplicated; targets are large and front-line states, not states that have just
announced aid; the acts became more violent in 2024; the answer is arrests and statements, rarely a step against
Russia; nothing shows that answering reduces later acts. China, tested the same way, raises its air activity near
Taiwan after presidential transits of the US but not after arms sales. A provisional comparison across eight senders
(lists of acts by Iran, Israel, China, Pakistan, North Korea, Belarus and India compiled for this project, 382 usable
acts) finds the same rule everywhere: the kind of act decides the answer, and whether the target is a democracy does
not. 9 of 37 headline tests survive correction.

**Trade** (`trade/notebooks/trade_influence.ipynb`): how great powers reshape regional markets, and whether
economic presence becomes political alignment. The Goldstein, Rivers and Tomz (2007) GATT/WTO result is replicated
(27 of 27 coefficients) and extended to 2025; joining is followed by more trade only after five years (+17%,
p<0.001), with a lead-up that warns against reading it as an effect. Chinese finance does not predict a later shift
in trade shares or UN voting. Restricting Huawei follows security alignment with the US (UN voting distance,
p<0.001; a US security tie, p=0.047), not trade dependence on China (p=0.66), on a list of 300 decisions by 104
states compiled for this project. 10 of 28 headline tests survive correction; none is a test of money or trade
buying alignment.

Six further projects have a folder and a statement of their question, and little or no analysis yet:
`markets/` (do bond and
prediction markets know who will win), `climate/` (climate shocks, food scarcity and
political change), `drafting/` (who bears Russia's war deaths), `chokepoints/` (closed
straits and outside pressure to end wars), `fishing/` (El Niño and fishing disputes),
and `training/` (military training as influence).

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

for s in cyber/scripts/[0-9]*.py; do MPLBACKEND=Agg .venv/bin/python "$s"; done   # about nine minutes
for s in economy/scripts/[0-9]*.py; do .venv/bin/python "$s"; done
```

Each folder has the same layout: `data/raw/` (source files, never edited), `scripts/`
(numbered, run in order), `data/processed/` and `artifacts/` (generated tables and
figures), and `notebooks/` (the write-up, which reads the generated files). Re-running the
scripts reproduces every table and figure.

`cyber/notebooks/working_log.ipynb` is the step-by-step record of how the cyber analysis
developed, including the original headline and the tests that overturned it.

## Data credits and licence

- **DCID 2.0**: Maness, Valeriano, Hedgecock, Macias and Jensen, Dyadic Cyber Incident and
  Campaign Dataset.
- **EuRepoC**: European Repository of Cyber Incidents, Global Dataset v1.3,
  <https://doi.org/10.5281/zenodo.14965395>, licensed CC BY-NC 4.0. Because of that licence
  this repository is for non-commercial use.
- **Correlates of War**: Militarized Interstate Disputes 5.0, Inter-State War Data 4.0,
  National Material Capabilities 6.0.
- **Maddison Project Database 2023**: Bolt and van Zanden.
- **Price indices**: UK Office for National Statistics long-run Retail Prices Index (Open
  Government Licence); Federal Reserve Bank of Minneapolis Consumer Price Index 1800-.
- **World Bank**: Individuals using the Internet (% of population), indicator
  IT.NET.USER.ZS, licensed CC BY 4.0.
- **MITRE ATT&CK** and the Microsoft threat-actor naming catalog, used by `cyber/extension/`.
