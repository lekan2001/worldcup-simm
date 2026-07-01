"""
Fetch the historical international-results dataset and write:
  * data/results_full.csv  — full history (git-ignored, ~3.6 MB)
  * data/results.csv       — 2014+ subset used by the model (committed)

Source: martj42/international_results (CC-BY / public), the de-facto standard
open dataset of men's international football results, 1872-present.
"""

import sys
import pandas as pd

URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SINCE = "2014-01-01"


def main():
    print(f"Downloading {URL} ...")
    df = pd.read_csv(URL, parse_dates=["date"])
    df.to_csv("data/results_full.csv", index=False)
    print(f"  full: {len(df)} rows ({df.date.min().date()} -> {df.date.max().date()})")
    recent = df[df.date >= SINCE].copy()
    recent.to_csv("data/results.csv", index=False)
    print(f"  {SINCE}+: {len(recent)} rows -> data/results.csv")


if __name__ == "__main__":
    sys.exit(main())
