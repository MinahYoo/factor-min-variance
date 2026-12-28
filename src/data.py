"""data/ 폴더의 CSV를 읽는다."""
import pandas as pd

FF5 = ["mkt", "smb", "hml", "rmw", "cma"]


def month_start(s):
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def load_us(factor_file=None):
    """CRSP 월 수익률, 월별 시가총액 상위 30종목, 팩터 (PCA는 팩터 파일이 없다)"""
    r = pd.read_csv("data/returns_data.csv", parse_dates=["date"])
    top = pd.read_csv("data/permno_data.csv")
    universe = {pd.Timestamp(c): top[c].dropna().astype(int).tolist() for c in top.columns}
    held = {p for names in universe.values() for p in names}
    returns = r[r["permno"].isin(held)].pivot(index="date", columns="permno", values="ret")
    factors = None
    if factor_file:
        factors = pd.read_csv(f"data/{factor_file}", parse_dates=["date"]).set_index("date")
    return returns, factors, universe


def load_kr():
    """KOSPI 월 수익률, 월초 시가총액 상위 30종목, 한국 FF5 팩터와 무위험 수익률"""
    r = pd.read_csv("data/kr_monthly_returns.csv", dtype={"ticker": str})
    r["date"] = month_start(r["date"])
    r["ticker"] = r["ticker"].str.zfill(6)
    returns = r.pivot(index="date", columns="ticker", values="ret")

    top = pd.read_csv("data/kospi_top30.csv", dtype={"ticker": str})
    top["date"] = month_start(top["rebalance_date"])
    top["ticker"] = top["ticker"].str.zfill(6)
    universe = {t: g.sort_values("rank_by_marcap")["ticker"].tolist() for t, g in top.groupby("date")}

    f = pd.read_csv("data/ff5_model_south_korean.csv", encoding="utf-8-sig", index_col=0)
    f.index = pd.to_datetime(f.index, format="%b-%y")
    f = f.rename(columns={"Mrt-Rf": "mkt", "RF": "rf"}).rename(columns=str.lower).sort_index()
    return returns, f[FF5], universe, f["rf"]
