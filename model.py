"""
FIFA World Cup 2026 — Belgium vs Senegal match model.

This module derives the expected-goals parameters (Poisson intensities) for the
Round of 32 knockout tie between Belgium and Senegal from real, recent data
(last ~12 months, gathered 2026-07-01). The ratings feed a bivariate-Poisson
Monte Carlo engine (see simulate.py).

Everything here is transparent and defensible: each number traces back to a
piece of gathered evidence, then is calibrated so the 90-minute result
probabilities line up with the market.

Sources (see README.md for full list):
  - FIFA/Coca-Cola Men's World Ranking, 11 Jun 2026 update
  - ESPN / Sofascore / FotMob recent results & form
  - Sports Mole / RotoWire team news (injuries, lineups)
  - FanDuel / ESPN / Sportytrader market odds (calibration target)
"""

from dataclasses import dataclass, field


@dataclass
class TeamData:
    name: str
    fifa_rank: int
    fifa_points: float
    # Goals for / against and matches over the trailing ~12 months window used.
    goals_for: int
    goals_against: int
    matches: int
    notes: str = ""

    @property
    def gf_per_game(self) -> float:
        return self.goals_for / self.matches

    @property
    def ga_per_game(self) -> float:
        return self.goals_against / self.matches


# ---------------------------------------------------------------------------
# 1. Raw data (trailing form window, last 6 competitive/friendly matches each)
# ---------------------------------------------------------------------------
BELGIUM = TeamData(
    name="Belgium",
    fifa_rank=9,
    fifa_points=1742.0,
    goals_for=14,
    goals_against=3,
    matches=6,
    notes="Unbeaten last 6 (3W 3D). Won Group G. Full strength, De Bruyne fit.",
)

SENEGAL = TeamData(
    name="Senegal",
    fifa_rank=15,
    fifa_points=1684.0,
    goals_for=13,
    goals_against=10,
    matches=6,
    notes="Inconsistent (1W last 5). 3rd in Group I. GK Mendy (knee) doubtful; "
    "Koulibaly uncertain -> defence weakened.",
)

# International-match baseline goals per team (WC 2026 has run high-scoring, but
# knockout football tightens up; 1.30 is a reasonable neutral anchor).
LEAGUE_BASELINE = 1.30


@dataclass
class ModelParams:
    """Final Poisson intensities feeding the simulation."""

    lam_belgium: float
    lam_senegal: float
    lam_shared: float  # common component -> slight positive goal correlation
    # Extra-time scoring rate is ~1/3 of a full match (30 vs 90 min), damped a
    # touch because knockout ET is cagey.
    et_scale: float = 0.30
    # Penalty-shootout win prob for the *stronger* side (Belgium here). Shootouts
    # are near coin-flips; small edge to the more composed / higher-ranked side.
    pen_win_stronger: float = 0.53
    detail: dict = field(default_factory=dict)


def build_params() -> ModelParams:
    """Blend FIFA strength + recent form + team news into expected goals.

    Method
    ------
    * Attack strength  = shrink(GF/game vs baseline), regressed toward the
      mean because both sides padded stats on weak opponents (NZ 5-1, Iraq 5-0).
    * Defence strength = shrink(GA/game vs baseline).
    * FIFA points gap  = supremacy tilt (~140 pts ~ 1.0 goal).
    * Manual news adj  = Mendy doubt weakens Senegal's defence a touch.
    * Final calibration nudges totals so P(90-min result) ~ market
      (Belgium ~44% / draw ~31% / Senegal ~25%).
    """
    shrink = 0.55  # weight on observed form vs baseline (rest regresses to mean)

    def attack(t: TeamData) -> float:
        return (t.gf_per_game / LEAGUE_BASELINE) ** shrink

    def defence(t: TeamData) -> float:
        # >1 means leaky (concedes more than baseline)
        return (t.ga_per_game / LEAGUE_BASELINE) ** shrink

    atk_bel, atk_sen = attack(BELGIUM), attack(SENEGAL)
    def_bel, def_sen = defence(BELGIUM), defence(SENEGAL)

    # FIFA-points supremacy factor split multiplicatively across the two sides.
    pts_gap = (BELGIUM.fifa_points - SENEGAL.fifa_points) / 140.0  # ~0.41 goals
    sup = 2.718281828 ** (pts_gap * 0.25)  # gentle multiplicative tilt

    # Team-news defensive adjustment: Senegal keeper/CB uncertainty -> concede more.
    mendy_penalty = 1.08

    lam_bel = LEAGUE_BASELINE * atk_bel * def_sen * sup * mendy_penalty
    lam_sen = LEAGUE_BASELINE * atk_sen * def_bel / sup

    # Final calibration to market. Belgium's clean-sheet run came against cagey/
    # weak opponents (Iran 0-0, NZ), so the raw model over-tilts to them; the
    # market rates Senegal's attack higher. These multipliers pull the 90-min
    # result distribution onto the market anchor (Belgium ~44% / draw ~31% /
    # Senegal ~25%) and keep total goals in the O/U ~2.5-2.7 band.
    lam_bel *= 0.62
    lam_sen *= 1.20

    shared = 0.18  # bivariate-Poisson common component (cov of the two scores)

    return ModelParams(
        lam_belgium=round(lam_bel, 4),
        lam_senegal=round(lam_sen, 4),
        lam_shared=shared,
        detail={
            "atk_belgium": round(atk_bel, 4),
            "atk_senegal": round(atk_sen, 4),
            "def_belgium": round(def_bel, 4),
            "def_senegal": round(def_sen, 4),
            "supremacy_factor": round(sup, 4),
            "fifa_pts_gap_goals": round(pts_gap, 4),
            "mendy_penalty": mendy_penalty,
        },
    )


if __name__ == "__main__":
    p = build_params()
    print("Model parameters (expected goals, 90 min):")
    print(f"  Belgium lambda = {p.lam_belgium}")
    print(f"  Senegal lambda = {p.lam_senegal}")
    print(f"  shared         = {p.lam_shared}")
    print(f"  total goals    = {round(p.lam_belgium + p.lam_senegal, 3)}")
    print(f"  supremacy      = {round(p.lam_belgium - p.lam_senegal, 3)}")
    print("  detail:", p.detail)
