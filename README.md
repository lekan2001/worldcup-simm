# 🇧🇪 Belgium vs 🇸🇳 Senegal — FIFA World Cup 2026 Simulator

A data-driven Monte Carlo simulator for the **Round of 32** knockout tie between
**Belgium** and **Senegal**, Lumen Field, Seattle — **1 Jul 2026, 20:00 UTC**.

It gathers recent (last ~12 months) real data on both sides, builds a
bivariate-Poisson expected-goals model calibrated to the betting market, and runs
**1,000,000,000 simulations** — including the probability that **both teams
score**.

---

## Headline results (1,000,000,000 simulations)

| 90-minute result | Probability |
|---|---|
| **Belgium win** | **46.60%** |
| Draw | 27.77% |
| **Senegal win** | **25.63%** |

| Knockout advancement (incl. extra time + penalties) | Probability |
|---|---|
| **Belgium advance** | **62.20%** |
| **Senegal advance** | **37.80%** |

| Both Teams To Score (regulation) | Probability |
|---|---|
| **Yes** | **53.69%** |
| No | 46.31% |

| Total goals O/U 2.5 (regulation) | Probability |
|---|---|
| Over 2.5 | 47.96% |
| Under 2.5 | 52.04% |

**Expected goals:** Belgium **1.53**, Senegal **1.10**, total **2.63**.

**Most likely scorelines (90'):** 1-1 (12.3%) · 1-0 (11.6%) · 2-1 (9.3%) ·
0-0 (8.6%) · 0-1 (8.0%) · 2-0 (7.8%).

> **Read:** Belgium are clear but not overwhelming favourites — a genuinely open,
> high-BTTS game. The single most likely 90-minute outcome is a **1-1 draw**, and
> a large slice of Belgium's edge is only realised in **extra time / penalties**
> (46.6% → 62.2%). Senegal's live attack keeps *both teams score* above a
> coin-flip.

---

## Data used (gathered 2026-07-01, trailing ~12 months)

| Signal | 🇧🇪 Belgium | 🇸🇳 Senegal |
|---|---|---|
| FIFA rank (11 Jun 2026) | #9 — 1742 pts | #15 — 1684 pts |
| Group stage | **Won Group G** (topped Egypt, Iran, NZ) | 3rd, Group I (3 pts, 1W-0D-2L) |
| WC group results | 1-1 Egypt, 0-0 Iran, 5-1 New Zealand | 1-3 France, 2-3 Norway, 5-0 Iraq |
| Recent friendlies | 2-0 Croatia, 5-0 Tunisia | 2-3 USA, 0-0 Saudi Arabia |
| Last 6: goals for / against | 14 / 3 (0.50 conceded/gm) | 13 / 10 (1.67 conceded/gm) |
| Recent form | Unbeaten last 6 (3W 3D) | Inconsistent — 1W in last 5 |
| Team news | Full strength; **De Bruyne fit**; coach Rudi Garcia | **GK Édouard Mendy (knee) doubtful**; Koulibaly uncertain |
| Head-to-head | **None** — historic first meeting | |
| Market (90') | ~44% win (FanDuel +110 / +123) | ~25% win (+270); draw ~31% (+220) |
| Market (advance) | **-162 to advance (~62%)** | |
| Market total | O/U 2.5 | |

**Model read of the data:** Belgium's defensive solidity (0.5 conceded/game) is
partly a product of cagey/weak opponents (Iran 0-0, New Zealand), so the raw
ratings are calibrated back toward the market, which rates Senegal's attack
higher. Senegal's leaky defence (1.67/game) plus Mendy's fitness doubt is the
main reason *both teams score* clears 53%.

---

## Method

1. **`model.py`** — turns the data above into two Poisson expected-goals rates:
   - Attack & defence strengths from goals-for / goals-against per game, shrunk
     toward an international baseline (both sides padded stats on weak opponents).
   - A supremacy tilt from the FIFA-points gap (~140 pts ≈ 1 goal).
   - A team-news defensive penalty for Senegal (Mendy doubt).
   - A final light calibration so the 90-minute result and advancement
     probabilities line up with the market.
   - Result: **λ(Belgium) = 1.53, λ(Senegal) = 1.10, shared = 0.18**.

2. **`simulate.py`** — vectorised **bivariate-Poisson** Monte Carlo:
   - `B = X1 + X3`, `S = X2 + X3` with a shared component `X3` giving the small
     positive goal correlation real matches show.
   - Knockout logic: level after 90' → **extra time** (scoring ×0.30) → **penalty
     shootout** (Belgium 53% as the higher-ranked side).
   - Runs in numpy batches; the default 1e9 sims complete in ~2.5 minutes.

---

## Run it yourself

```bash
pip install -r requirements.txt

# full billion-sim run (writes results.json), ~2.5 min
python3 simulate.py -n 1000000000 -b 25000000 --json results.json

# quick 20M-sim sanity check (~10s)
python3 simulate.py -n 20000000 -b 20000000

# inspect the derived model parameters
python3 model.py
```

`results.json` in this repo is the saved output of the full billion-sim run.

---

## Sources

- FIFA/Coca-Cola Men's World Ranking — https://inside.fifa.com/fifa-world-ranking/men
- ESPN — Belgium results — https://www.espn.com/soccer/team/results/_/id/459/belgium
- ESPN — Senegal results — https://www.espn.com/soccer/team/results/_/id/654/senegal
- Sofascore — Belgium vs Senegal H2H & lineups — https://www.sofascore.com/football/match/senegal-belgium/rUbsOUb
- Sports Mole — team news / predicted XIs — https://www.sportsmole.co.uk/football/belgium/world-cup-2026/team-news/belgium-vs-senegal-injury-suspension-list-predicted-xis_600369.html
- RotoWire — picks, tips & odds — https://www.rotowire.com/soccer/article/belgium-vs-senegal-picks-tips-odds-best-bets-2026-world-cup-round-of-32-120526
- ESPN — match odds & spread — https://www.espn.com/soccer/odds/_/gameId/760493
- Sportytrader — model prediction & odds — https://www.sportytrader.com/en/betting-tips/belgium-senegal-356699/
- AiScore — head-to-head history — https://www.aiscore.com/head-to-head/soccer-belgium-vs-senegal

> ⚠️ This is a statistical model for interest/education, not betting advice.
> Football is high-variance — one match is decided by the tails, not the mean.
