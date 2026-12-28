"""python src/run.py us-3plus2 | us-ff5 | us-pca | kr-ff5"""
import sys

import pandas as pd

from backtest import backtest, performance
from data import load_kr, load_us

US_FACTORS = {"us-3plus2": "factors_data.csv", "us-ff5": "5factors_data.csv", "us-pca": None}


def run(name):
    if name in US_FACTORS:
        returns, factors, universe = load_us(US_FACTORS[name])
        rf, lookback, start, end = None, 60, "2010-01-01", "2024-11-01"
    else:
        # 한국 팩터 자료가 2022년 4월에 끝나므로 그때까지만 평가한다
        returns, factors, universe, rf = load_kr()
        lookback, start, end = 36, "2017-01-01", "2022-04-01"
    universe = {t: n for t, n in universe.items() if pd.Timestamp(start) <= t <= pd.Timestamp(end)}
    return backtest(returns, factors, universe, lookback, rf=rf)


if __name__ == "__main__":
    name = sys.argv[1]
    table = performance(*run(name))
    table.round(4).to_csv(f"results/{name}.csv")
    print(table.round(4))
