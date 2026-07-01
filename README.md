# 🇧🇪 Belgium vs 🇸🇳 Senegal — FIFA World Cup 2026 Simulator

A data-driven Monte Carlo simulator for the **Round of 32** knockout tie between
**Belgium** and **Senegal**, Lumen Field, Seattle — **1 Jul 2026, 20:00 UTC**.

It gathers recent (last ~12 months) real data on both sides, builds a
bivariate-Poisson expected-goals model calibrated to the betting market, and runs
**1,000,000,000 simulations** — including the probability that **both teams
score**.

It also ships a **properly fitted Dixon-Coles model** (`dixon_coles.py`) trained
by time-weighted maximum likelihood on ~12,000 real international matches, and a
**validation harness** (`validation.py`) that backtests out-of-sample with proper
scoring rules to check whether the models are over- or under-fit. See
[Model validation](#model-validation).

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

3. **`dixon_coles.py`** — the *data-fit* alternative to the hand-tuned `model.py`.
   A **Dixon-Coles (1997)** model: every team gets attack & defence ratings, plus
   a global home advantage and the low-score correlation term (ρ), estimated by
   **time-weighted maximum likelihood** on ~12,000 real matches (2014-present,
   trained strictly *before* the fixture date to avoid leakage). No market input,
   no manual nudges — purely data.

---

## Model validation

Is the model over- or under-fit? We answer it with numbers, not vibes:
`validation.py` runs a **strict time-based backtest** — train on matches before
2024-01-01, test on the 2,623 matches in `[2024-01-01, 2026-07-01)` — and scores
probabilistic 1X2 predictions with **log-loss**, **Brier**, and **RPS** (the
proper ordinal metric for football). The over/under-fit signal is the *gap*
between in-sample and out-of-sample loss.

**Backtest (out-of-sample):**

| Model | train LL | test LL | gap | test Brier | test RPS |
|---|---|---|---|---|---|
| Base rate (constant) | 1.0505 | 1.0541 | +0.004 | 0.636 | 0.227 |
| Poisson independent (ρ=0) | 0.8728 | 0.8700 | −0.003 | 0.511 | 0.168 |
| **Dixon-Coles (full)** | **0.8726** | **0.8697** | **−0.003** | **0.510** | **0.168** |

Test loss ≈ train loss (gap ≈ 0, slightly *negative*) and far below the
base-rate floor ⇒ **not overfit, and not underfit** relative to what's learnable
from goals data. ρ adds only a whisker over independent Poisson.

**Regularisation sweep** (ridge `reg`): test loss is flat-to-best at low `reg`
(0.01–0.1) with **no train/test gap opening up** — with ~9,300 training matches
the model has plenty of data and *does not* overfit. Only at heavy `reg ≥ 10` does
it start to **underfit** (both losses rise). The default `reg=1.0` was very
slightly over-regularised.

**Time-decay sweep** (`xi`): a gentle decay (half-life ~3–4 years, `xi≈0.0005`)
minimises test loss; aggressive recency weighting (`xi≥0.003`) throws away data
and hurts. The original default `xi=0.0018` (half-life 385 d) was a touch too
aggressive.

**Calibration:** the reliability diagram (`calibration.png`) tracks the diagonal
closely across all probability bins (e.g. predicted 0.65 → observed 0.65,
predicted 0.85 → observed 0.86) — well-calibrated out-of-sample, with only mild
under-confidence in the mid-range.

### Verdict on over/under-fitting

- The **hand-tuned `model.py`** is structurally *simple* (high bias) and its
  agreement with the market is partly *self-fulfilling* (two multipliers were
  tuned to the market line). Its billion simulations add **precision, not
  accuracy** — MC error → 0 while model error is unchanged.
- The **fitted Dixon-Coles** model is, by the backtest, **neither over- nor
  under-fit**: test loss matches train loss and beats the base-rate floor by a
  wide margin, and it's well-calibrated. If anything the *initial* hyper-params
  leaned slightly toward under-fitting (too much regularisation + too-aggressive
  recency); the out-of-sample-optimal settings are `xi≈0.0005, reg≈0.1`.

### Independent cross-check on the fixture

Trained on data only (no market, no injury news), Dixon-Coles lands close to the
market-calibrated `model.py` — strong mutual corroboration:

| | `model.py` (v1, market-cal.) | Dixon-Coles (default) | Dixon-Coles (tuned `xi=.0005,reg=.1`) |
|---|---|---|---|
| Belgium xG | 1.53 | 1.54 | 1.48 |
| Senegal xG | 1.10 | 1.15 | 0.91 |
| Belgium win | 46.6% | 45.5% | 49.8% |
| Draw | 27.8% | 27.2% | 27.6% |
| Senegal win | 25.6% | 27.3% | 22.5% |
| Both teams score | 53.7% | 54.5% | 46.7% |

The spread across configs comes from **one lever — recency weighting**: weight
recent games more and Senegal's attacking form + Belgium's draws lift Senegal and
BTTS; weight the long run more and Belgium's elite track record dominates. Note
Dixon-Coles **cannot see Mendy's injury** (it's rating-based), which is exactly
the kind of signal the hand model encodes manually — so the two are complementary.

---

## Run it yourself

```bash
pip install -r requirements.txt
python3 fetch_data.py            # download the historical dataset (writes data/)

# --- hand-tuned Monte Carlo (v1) ---
python3 simulate.py -n 1000000000 -b 25000000 --json results.json  # full 1e9, ~2.5 min
python3 simulate.py -n 20000000 -b 20000000                        # quick check, ~10s
python3 model.py                                                   # inspect params

# --- fitted Dixon-Coles (v2) ---
python3 dixon_coles.py --home Belgium --away Senegal --before 2026-07-01
python3 dixon_coles.py --home Belgium --away Senegal --before 2026-07-01 --xi 0.0005 --reg 0.1

# --- validation: backtest, complexity sweeps, calibration plot ---
python3 validation.py            # writes calibration.png
```

`results.json` is the saved billion-sim output; `calibration.png` is the
out-of-sample reliability diagram.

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
- Historical results dataset (Dixon-Coles training data) — martj42/international_results — https://github.com/martj42/international_results

> ⚠️ This is a statistical model for interest/education, not betting advice.
> Football is high-variance — one match is decided by the tails, not the mean.
