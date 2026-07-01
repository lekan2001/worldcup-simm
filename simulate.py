"""
Bivariate-Poisson Monte Carlo engine for Belgium vs Senegal (WC 2026, R32).

Runs N simulations (default 1,000,000,000) in vectorised numpy batches.

Match model
-----------
Regulation (90'):  scores drawn from a bivariate Poisson via the trivariate
    reduction  B = X1 + X3,  S = X2 + X3  with
        X1 ~ Pois(lam_B - lam_shared)
        X2 ~ Pois(lam_S - lam_shared)
        X3 ~ Pois(lam_shared)        # shared component -> positive goal corr.
    This reproduces the marginal means (lam_B, lam_S) while giving the small
    positive correlation real football scores exhibit.

Knockout (advancement): if level after 90', play extra time (30', scoring rate
    scaled by et_scale); if still level, a penalty shootout decided by a biased
    coin (pen_win_stronger for Belgium).

Reported metrics
----------------
  * 90-minute result: Belgium win / draw / Senegal win
  * Who advances (incl. ET + penalties)
  * Both teams to score (BTTS) — regulation time  <-- explicitly requested
  * Over/Under 2.5 goals (regulation)
  * Expected goals per side, average total goals
  * Most likely scorelines (regulation)
"""

import argparse
import time

import numpy as np

from model import BELGIUM, SENEGAL, build_params


def _simulate_batch(rng, n, lam_b, lam_s, lam_shared, et_scale, pen_p):
    """Simulate `n` matches; return per-batch accumulators (Python ints/floats)."""
    x1 = rng.poisson(lam_b - lam_shared, n)
    x2 = rng.poisson(lam_s - lam_shared, n)
    x3 = rng.poisson(lam_shared, n)
    b = x1 + x3           # Belgium regulation goals
    s = x2 + x3           # Senegal regulation goals

    bel_win = b > s
    sen_win = s > b
    draw = ~(bel_win | sen_win)

    btts = (b >= 1) & (s >= 1)
    total = b + s
    over25 = total >= 3

    # --- Advancement (only drawn matches need extra time / penalties) ---
    adv_bel = bel_win.copy()
    # extra time for the drawn subset
    draw_idx = np.flatnonzero(draw)
    if draw_idx.size:
        m = draw_idx.size
        etb = rng.poisson(lam_b * et_scale, m)
        ets = rng.poisson(lam_s * et_scale, m)
        et_bel_win = etb > ets
        et_sen_win = ets > etb
        et_draw = ~(et_bel_win | et_sen_win)
        # penalties for those still level
        pen = rng.random(int(et_draw.sum())) < pen_p  # True => Belgium wins
        resolved = et_bel_win.copy()
        resolved[et_draw] = pen
        adv_bel[draw_idx] = resolved

    # scoreline tallies (cap at 6 for the histogram; higher lumped into 6)
    bc = np.clip(b, 0, 6)
    sc = np.clip(s, 0, 6)
    score_hist = np.zeros((7, 7), dtype=np.int64)
    np.add.at(score_hist, (bc, sc), 1)

    return {
        "bel_win": int(bel_win.sum()),
        "sen_win": int(sen_win.sum()),
        "draw": int(draw.sum()),
        "adv_bel": int(adv_bel.sum()),
        "btts": int(btts.sum()),
        "over25": int(over25.sum()),
        "goals_b": int(b.sum(dtype=np.int64)),
        "goals_s": int(s.sum(dtype=np.int64)),
        "score_hist": score_hist,
    }


def run(n_sims=1_000_000_000, batch=25_000_000, seed=20260701, verbose=True):
    p = build_params()
    rng = np.random.default_rng(seed)

    acc = {
        "bel_win": 0, "sen_win": 0, "draw": 0, "adv_bel": 0,
        "btts": 0, "over25": 0, "goals_b": 0, "goals_s": 0,
    }
    score_hist = np.zeros((7, 7), dtype=np.int64)

    done = 0
    t0 = time.time()
    while done < n_sims:
        n = min(batch, n_sims - done)
        r = _simulate_batch(
            rng, n, p.lam_belgium, p.lam_senegal, p.lam_shared,
            p.et_scale, p.pen_win_stronger,
        )
        for k in acc:
            acc[k] += r[k]
        score_hist += r["score_hist"]
        done += n
        if verbose:
            pct = 100 * done / n_sims
            print(f"\r  simulated {done:,} / {n_sims:,} ({pct:5.1f}%)  "
                  f"[{time.time() - t0:5.1f}s]", end="", flush=True)
    if verbose:
        print()

    return _summarise(n_sims, acc, score_hist, p, time.time() - t0)


def _summarise(n, acc, score_hist, p, elapsed):
    def pct(x):
        return 100.0 * x / n

    # top scorelines
    flat = [((i, j), int(score_hist[i, j])) for i in range(7) for j in range(7)]
    flat.sort(key=lambda kv: kv[1], reverse=True)
    top_scores = [(f"{i}-{j}", pct(c)) for (i, j), c in flat[:8]]

    return {
        "n_sims": n,
        "elapsed_s": round(elapsed, 1),
        "params": {
            "lam_belgium": p.lam_belgium,
            "lam_senegal": p.lam_senegal,
            "lam_shared": p.lam_shared,
            "et_scale": p.et_scale,
            "pen_win_belgium": p.pen_win_stronger,
        },
        "result_90": {
            "belgium_win": pct(acc["bel_win"]),
            "draw": pct(acc["draw"]),
            "senegal_win": pct(acc["sen_win"]),
        },
        "advance": {
            "belgium": pct(acc["adv_bel"]),
            "senegal": 100.0 - pct(acc["adv_bel"]),
        },
        "btts": {
            "yes": pct(acc["btts"]),
            "no": 100.0 - pct(acc["btts"]),
        },
        "over_under_2_5": {
            "over": pct(acc["over25"]),
            "under": 100.0 - pct(acc["over25"]),
        },
        "expected_goals": {
            "belgium": acc["goals_b"] / n,
            "senegal": acc["goals_s"] / n,
            "total": (acc["goals_b"] + acc["goals_s"]) / n,
        },
        "top_scorelines_90": top_scores,
    }


def _print_report(res):
    print("\n" + "=" * 62)
    print(" FIFA WORLD CUP 2026 — ROUND OF 32")
    print(f" {BELGIUM.name}  vs  {SENEGAL.name}")
    print(" Lumen Field, Seattle — 1 Jul 2026, 20:00 UTC")
    print("=" * 62)
    print(f" Simulations: {res['n_sims']:,}   (engine time {res['elapsed_s']}s)")
    pr = res["params"]
    print(f" xG model: Belgium {pr['lam_belgium']}  |  Senegal {pr['lam_senegal']}"
          f"  (shared {pr['lam_shared']})")
    print("-" * 62)
    r = res["result_90"]
    print(" 90-MINUTE RESULT")
    print(f"   Belgium win .......... {r['belgium_win']:5.2f}%")
    print(f"   Draw ................. {r['draw']:5.2f}%")
    print(f"   Senegal win .......... {r['senegal_win']:5.2f}%")
    a = res["advance"]
    print(" ADVANCE TO ROUND OF 16 (incl. extra time + penalties)")
    print(f"   Belgium .............. {a['belgium']:5.2f}%")
    print(f"   Senegal .............. {a['senegal']:5.2f}%")
    b = res["btts"]
    print(" BOTH TEAMS TO SCORE (regulation)")
    print(f"   Yes .................. {b['yes']:5.2f}%")
    print(f"   No ................... {b['no']:5.2f}%")
    ou = res["over_under_2_5"]
    print(" TOTAL GOALS O/U 2.5 (regulation)")
    print(f"   Over 2.5 ............. {ou['over']:5.2f}%")
    print(f"   Under 2.5 ............ {ou['under']:5.2f}%")
    eg = res["expected_goals"]
    print(" EXPECTED GOALS")
    print(f"   Belgium {eg['belgium']:.3f}   Senegal {eg['senegal']:.3f}"
          f"   Total {eg['total']:.3f}")
    print(" MOST LIKELY SCORELINES (90 min)")
    for sc, pcnt in res["top_scorelines_90"]:
        print(f"   {sc} ................... {pcnt:5.2f}%")
    print("=" * 62)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Belgium vs Senegal Monte Carlo")
    ap.add_argument("-n", "--n-sims", type=int, default=1_000_000_000)
    ap.add_argument("-b", "--batch", type=int, default=25_000_000)
    ap.add_argument("--seed", type=int, default=20260701)
    ap.add_argument("--json", metavar="PATH", help="write results as JSON")
    args = ap.parse_args()

    res = run(args.n_sims, args.batch, args.seed)
    _print_report(res)

    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nWrote {args.json}")
