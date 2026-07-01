"""
Validation harness: measure whether the models are over- or under-fit.

We do a strict time-based backtest (train on the past, test on a held-out later
period) and score probabilistic 1X2 predictions with proper scoring rules:

  * log-loss  (multiclass cross-entropy)   - lower is better
  * Brier     (mean squared prob error)    - lower is better
  * RPS       (ranked probability score, the standard ordinal metric for
              football; respects that draw sits "between" the two wins)

The over/under-fit diagnosis comes from the *gap* between in-sample (train) and
out-of-sample (test) scores, swept across model complexity:

  * Underfit  -> high loss on BOTH train and test (model too rigid).
  * Overfit   -> low train loss, high test loss (model memorised noise).
  * Good fit  -> low test loss, small train/test gap.

We sweep the ridge penalty `reg` (regularisation strength) and the time-decay
`xi`, and compare a base-rate model, an independent-Poisson model, and full
Dixon-Coles. A reliability diagram checks probability calibration.

Run:  python3 validation.py --data data/results.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from dixon_coles import load_matches, fit


# ---------------------------------------------------------------------------
# Proper scoring rules  (outcomes coded 0=home win, 1=draw, 2=away win)
# ---------------------------------------------------------------------------
def _onehot(y, k=3):
    o = np.zeros((len(y), k))
    o[np.arange(len(y)), y] = 1.0
    return o


def log_loss(probs, y):
    p = np.clip(probs[np.arange(len(y)), y], 1e-15, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs, y):
    o = _onehot(y)
    return float(np.mean(np.sum((probs - o) ** 2, axis=1)))


def rps(probs, y):
    # ordinal cumulative: home < draw < away
    o = _onehot(y)
    cp = np.cumsum(probs, axis=1)
    co = np.cumsum(o, axis=1)
    return float(np.mean(np.sum((cp - co) ** 2, axis=1)[:] / (probs.shape[1] - 1)))


def outcome_code(row):
    if row.home_score > row.away_score:
        return 0
    if row.home_score == row.away_score:
        return 1
    return 2


# ---------------------------------------------------------------------------
# Prediction backends
# ---------------------------------------------------------------------------
def predict_dc(model, df):
    """Predicted (p_home, p_draw, p_away) for every row using a DC model."""
    out = np.empty((len(df), 3))
    for k, row in enumerate(df.itertuples(index=False)):
        o = model.outcome_probs(row.home_team, row.away_team, neutral=bool(row.neutral))
        out[k] = (o["p_home"], o["p_draw"], o["p_away"])
    return out


def predict_baserate(train_df, n):
    """Constant prediction = training-set base rates. The underfit floor."""
    y = train_df.apply(outcome_code, axis=1).to_numpy()
    rates = np.array([(y == 0).mean(), (y == 1).mean(), (y == 2).mean()])
    return np.tile(rates, (n, 1))


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def evaluate(probs, y, label):
    return {
        "model": label,
        "log_loss": log_loss(probs, y),
        "brier": brier(probs, y),
        "rps": rps(probs, y),
    }


def reliability(probs, y, bins=10):
    """Reliability of P(home win): predicted vs observed frequency per bin."""
    p_home = probs[:, 0]
    home_won = (y == 0).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p_home >= lo) & (p_home < hi if i < bins - 1 else p_home <= hi)
        if m.sum() == 0:
            continue
        rows.append((0.5 * (lo + hi), p_home[m].mean(), home_won[m].mean(), int(m.sum())))
    return rows


def run_backtest(data, split, before, xi=0.0018, reg=1.0):
    train = load_matches(data, end=split)
    test = load_matches(data, start=split, end=before)
    y_tr = train.apply(outcome_code, axis=1).to_numpy()
    y_te = test.apply(outcome_code, axis=1).to_numpy()

    print(f"Train: {len(train):>6} matches (< {split})")
    print(f"Test:  {len(test):>6} matches [{split}, {before})")
    print()

    # --- fit full DC once at the reference hyper-params ---
    dc = fit(train, xi=xi, reg=reg)
    dc_indep = replace(dc, rho=0.0)          # ablate the low-score correction
    dc_indep.base = dc.base

    results = []
    # base rate
    results.append(("Base rate (constant)",
                    predict_baserate(train, len(y_te)), y_te,
                    predict_baserate(train, len(y_tr)), y_tr))
    # independent Poisson (no rho)
    results.append(("Poisson independent (rho=0)",
                    predict_dc(dc_indep, test), y_te,
                    predict_dc(dc_indep, train), y_tr))
    # full Dixon-Coles
    results.append(("Dixon-Coles (full)",
                    predict_dc(dc, test), y_te,
                    predict_dc(dc, train), y_tr))

    print(f"{'model':<30}{'train LL':>10}{'test LL':>10}{'gap':>8}"
          f"{'test Brier':>12}{'test RPS':>10}")
    print("-" * 80)
    for label, p_te, yy_te, p_tr, yy_tr in results:
        tr = log_loss(p_tr, yy_tr)
        te = log_loss(p_te, yy_te)
        b = brier(p_te, yy_te)
        r = rps(p_te, yy_te)
        print(f"{label:<30}{tr:>10.4f}{te:>10.4f}{te - tr:>8.4f}{b:>12.4f}{r:>10.4f}")
    print()
    return train, test, y_tr, y_te, dc


def sweep_regularisation(train, test, y_tr, y_te, xi=0.0018):
    print("Regularisation sweep (Dixon-Coles) — train vs test log-loss")
    print(f"{'reg':>8}{'train LL':>12}{'test LL':>12}{'gap':>10}   verdict")
    print("-" * 60)
    prev = None
    for reg in [0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 40.0]:
        m = fit(train, xi=xi, reg=reg)
        p_tr = predict_dc(m, train)
        p_te = predict_dc(m, test)
        tr, te = log_loss(p_tr, y_tr), log_loss(p_te, y_te)
        verdict = ""
        if te - tr > 0.03:
            verdict = "<- overfit (big gap)"
        elif tr > 1.00:
            verdict = "<- underfit (high train)"
        print(f"{reg:>8}{tr:>12.4f}{te:>12.4f}{te - tr:>10.4f}   {verdict}")
    print()


def sweep_timedecay(train, test, y_tr, y_te, reg=1.0):
    print("Time-decay sweep (xi) — test log-loss (half-life in days)")
    print(f"{'xi':>10}{'half-life':>12}{'test LL':>12}")
    print("-" * 36)
    for xi in [0.0, 0.0005, 0.0009, 0.0018, 0.003, 0.006]:
        m = fit(train, xi=xi, reg=reg)
        p_te = predict_dc(m, test)
        te = log_loss(p_te, y_te)
        hl = "inf" if xi == 0 else f"{np.log(2) / xi:.0f}"
        print(f"{xi:>10}{hl:>12}{te:>12.4f}")
    print()


def plot_reliability(dc, test, y_te, path="calibration.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probs = predict_dc(dc, test)
    rows = reliability(probs, y_te, bins=10)
    mids = [r[1] for r in rows]      # mean predicted
    obs = [r[2] for r in rows]       # observed freq
    ns = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(mids, obs, "o-", color="#c0392b", label="Dixon-Coles")
    for x, yv, n in zip(mids, obs, ns):
        ax.annotate(str(n), (x, yv), textcoords="offset points",
                    xytext=(4, -10), fontsize=7, color="gray")
    ax.set_xlabel("Predicted P(home/team-1 win)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram — out-of-sample (n per bin annotated)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"Wrote {path}")

    print("\nCalibration table (P home win):")
    print(f"{'mean pred':>12}{'observed':>12}{'n':>8}")
    for _, mp, ob, n in rows:
        print(f"{mp:>12.3f}{ob:>12.3f}{n:>8}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/results.csv")
    ap.add_argument("--split", default="2024-01-01", help="train/test boundary")
    ap.add_argument("--before", default="2026-07-01", help="drop the fixture + after")
    ap.add_argument("--xi", type=float, default=0.0018)
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--plot", default="calibration.png")
    args = ap.parse_args()

    print("=" * 80)
    print(" MODEL VALIDATION — time-based backtest (proper scoring rules)")
    print("=" * 80)
    train, test, y_tr, y_te, dc = run_backtest(
        args.data, args.split, args.before, xi=args.xi, reg=args.reg)
    sweep_regularisation(train, test, y_tr, y_te, xi=args.xi)
    sweep_timedecay(train, test, y_tr, y_te, reg=args.reg)
    plot_reliability(dc, test, y_te, path=args.plot)
