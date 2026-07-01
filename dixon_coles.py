"""
Dixon-Coles (1997) international-football model, fit by time-weighted maximum
likelihood on real historical results.

This is the "properly fitted" counterpart to the hand-tuned model in model.py.
Instead of two eyeballed lambdas, every team gets an *attack* and *defence*
rating estimated from thousands of matches, with a global home-advantage term
and the Dixon-Coles low-score correlation correction (rho). Recent matches count
for more via an exponential time-decay weight.

Fitting strategy (fast + robust):
  1. Attack / defence / home-advantage via weighted Poisson MLE.
     The independence Poisson log-likelihood is convex; we minimise it with an
     analytic gradient (L-BFGS-B) plus a small ridge penalty that both fixes the
     attack/defence gauge freedom and regularises the fit.
  2. rho (low-score dependence) via a 1-D search holding the ratings fixed.

References:
  Dixon & Coles (1997), "Modelling Association Football Scores and
  Inefficiencies in the Football Betting Market".
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_matches(path: str, start=None, end=None) -> pd.DataFrame:
    """Load results.csv (martj42 schema) and normalise columns.

    Columns: date, home_team, away_team, home_score, away_score, neutral.
    `end` is exclusive so you can train strictly before a fixture date.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] < pd.Timestamp(end)]
    df = df.reset_index(drop=True)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    if df["neutral"].dtype == object:
        df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    return df


# ---------------------------------------------------------------------------
# Dixon-Coles low-score correction
# ---------------------------------------------------------------------------
def _tau(x, y, lam, mu, rho):
    """Dixon-Coles adjustment for 0-0, 1-0, 0-1, 1-1 scorelines (vectorised)."""
    t = np.ones_like(lam, dtype=float)
    m00 = (x == 0) & (y == 0)
    m10 = (x == 1) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m11 = (x == 1) & (y == 1)
    t = np.where(m00, 1.0 - lam * mu * rho, t)
    t = np.where(m10, 1.0 + mu * rho, t)
    t = np.where(m01, 1.0 + lam * rho, t)
    t = np.where(m11, 1.0 - rho, t)
    return t


@dataclass
class DCModel:
    teams: list[str]
    attack: dict[str, float]
    defence: dict[str, float]
    home_adv: float
    rho: float
    xi: float
    reg: float
    ref_date: pd.Timestamp
    global_home: float  # fallback attack/defence 0 already; keeps avg goals sane

    # -- rates for a fixture --
    def rates(self, home: str, away: str, neutral: bool = False):
        ah = self.attack.get(home, 0.0)
        aa = self.attack.get(away, 0.0)
        dh = self.defence.get(home, 0.0)
        da = self.defence.get(away, 0.0)
        h = 0.0 if neutral else self.home_adv
        lam = np.exp(self.base + ah - da + h)   # home / team1 goals
        mu = np.exp(self.base + aa - dh)        # away / team2 goals
        return float(lam), float(mu)

    def score_matrix(self, home, away, neutral=False, max_goals=15):
        lam, mu = self.rates(home, away, neutral)
        i = np.arange(max_goals + 1)
        # independent Poisson pmf outer product
        from scipy.stats import poisson
        ph = poisson.pmf(i, lam)
        pa = poisson.pmf(i, mu)
        mat = np.outer(ph, pa)
        # DC correction on the 2x2 low-score corner
        rho = self.rho
        mat[0, 0] *= 1.0 - lam * mu * rho
        mat[1, 0] *= 1.0 + mu * rho
        mat[0, 1] *= 1.0 + lam * rho
        mat[1, 1] *= 1.0 - rho
        mat = np.clip(mat, 0, None)
        mat /= mat.sum()
        return mat, lam, mu

    def outcome_probs(self, home, away, neutral=False, max_goals=15):
        """Return dict of 1X2, BTTS, over/under 2.5 for the fixture."""
        mat, lam, mu = self.score_matrix(home, away, neutral, max_goals)
        n = mat.shape[0]
        idx = np.arange(n)
        H = np.tril(mat, -1).sum()          # home goals > away goals
        A = np.triu(mat, 1).sum()           # away > home
        D = np.trace(mat)
        btts = mat[1:, 1:].sum()
        totals = idx[:, None] + idx[None, :]
        over25 = mat[totals >= 3].sum()
        return {
            "p_home": float(H), "p_draw": float(D), "p_away": float(A),
            "btts_yes": float(btts), "over25": float(over25),
            "lam_home": lam, "lam_away": mu,
        }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit(df: pd.DataFrame, xi: float = 0.0018, reg: float = 1.0,
        ref_date=None, verbose=False) -> DCModel:
    """Fit attack/defence/home by weighted Poisson MLE, then rho by 1-D search.

    xi   : time-decay rate per day (0 => no decay). exp(-xi * age_days).
           xi=0.0018 ~ half-life ~ 385 days, a common football choice.
    reg  : ridge penalty on attack/defence (fixes gauge + regularises).
    """
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    tidx = {t: k for k, t in enumerate(teams)}
    nt = len(teams)

    hi = df["home_team"].map(tidx).to_numpy()
    ai = df["away_team"].map(tidx).to_numpy()
    hs = df["home_score"].to_numpy(float)
    as_ = df["away_score"].to_numpy(float)
    neutral = df["neutral"].to_numpy(bool)
    not_neutral = (~neutral).astype(float)

    ref = pd.Timestamp(ref_date) if ref_date is not None else df["date"].max()
    age = (ref - df["date"]).dt.days.to_numpy(float)
    w = np.exp(-xi * age)                      # time-decay weights
    w = w / w.mean()                           # normalise (keeps reg scale sane)

    base = np.log((hs.sum() + as_.sum()) / (2.0 * len(df)))  # global mean goals

    # params: [attack(nt), defence(nt), home_adv]
    def unpack(p):
        return p[:nt], p[nt:2 * nt], p[2 * nt]

    def negll_grad(p):
        atk, dfc, h = unpack(p)
        eta_h = base + atk[hi] - dfc[ai] + h * not_neutral
        eta_a = base + atk[ai] - dfc[hi]
        lam = np.exp(eta_h)
        mu = np.exp(eta_a)
        # weighted Poisson negative log-lik (drop constant log factorials)
        nll = np.sum(w * (lam - hs * eta_h + mu - as_ * eta_a))
        nll += reg * (np.sum(atk ** 2) + np.sum(dfc ** 2))  # ridge / gauge

        # gradients
        r_h = w * (lam - hs)     # d nll / d eta_h
        r_a = w * (mu - as_)     # d nll / d eta_a
        g_atk = np.bincount(hi, r_h, nt) + np.bincount(ai, r_a, nt) + 2 * reg * atk
        g_dfc = -np.bincount(ai, r_h, nt) - np.bincount(hi, r_a, nt) + 2 * reg * dfc
        g_h = np.sum(r_h * not_neutral)
        return nll, np.concatenate([g_atk, g_dfc, [g_h]])

    p0 = np.zeros(2 * nt + 1)
    p0[2 * nt] = 0.25  # home-adv start
    res = minimize(negll_grad, p0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-10})
    atk, dfc, h = unpack(res.x)

    # --- fit rho given the fitted rates ---
    lam = np.exp(base + atk[hi] - dfc[ai] + h * not_neutral)
    mu = np.exp(base + atk[ai] - dfc[hi])

    def rho_nll(rho):
        t = _tau(hs, as_, lam, mu, rho)
        t = np.clip(t, 1e-9, None)
        return -np.sum(w * np.log(t))

    r = minimize_scalar(rho_nll, bounds=(-0.2, 0.2), method="bounded")
    rho = float(r.x)

    if verbose:
        print(f"[fit] teams={nt} matches={len(df)} xi={xi} reg={reg} "
              f"home_adv={h:.3f} rho={rho:.4f} conv={res.success}")

    m = DCModel(
        teams=teams,
        attack={t: float(atk[k]) for t, k in tidx.items()},
        defence={t: float(dfc[k]) for t, k in tidx.items()},
        home_adv=float(h), rho=rho, xi=xi, reg=reg, ref_date=ref,
        global_home=float(h),
    )
    m.base = float(base)  # attach base rate
    return m


# attach `base` attribute default
DCModel.base = 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fit Dixon-Coles and predict a fixture")
    ap.add_argument("--data", default="data/results.csv")
    ap.add_argument("--home", default="Belgium")
    ap.add_argument("--away", default="Senegal")
    ap.add_argument("--neutral", action="store_true", default=True)
    ap.add_argument("--before", default="2026-07-01",
                    help="train strictly before this date (avoid leakage)")
    ap.add_argument("--xi", type=float, default=0.0018)
    ap.add_argument("--reg", type=float, default=1.0)
    args = ap.parse_args()

    df = load_matches(args.data, end=args.before)
    model = fit(df, xi=args.xi, reg=args.reg, verbose=True)
    out = model.outcome_probs(args.home, args.away, neutral=args.neutral)
    print(f"\nDixon-Coles prediction (neutral={args.neutral}), "
          f"trained on {len(df)} matches before {args.before}:")
    print(f"  {args.home}  xG = {out['lam_home']:.3f}")
    print(f"  {args.away}  xG = {out['lam_away']:.3f}")
    print(f"  P({args.home} win) = {100*out['p_home']:.2f}%")
    print(f"  P(draw)          = {100*out['p_draw']:.2f}%")
    print(f"  P({args.away} win) = {100*out['p_away']:.2f}%")
    print(f"  Both teams score = {100*out['btts_yes']:.2f}%")
    print(f"  Over 2.5 goals   = {100*out['over25']:.2f}%")
