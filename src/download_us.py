"""미국 자료 내려받기: CRSP(WRDS 계정 필요), Fama-French, FRED."""
import os

import pandas as pd
import pandas_datareader as pdr
import wrds

START, END = "2005-01-01", "2025-02-01"
UNIVERSE_START, UNIVERSE_END = "2010-01-01", "2024-11-01"

RETURNS_SQL = """
    SELECT date_trunc('month', date)::date AS date, permno, ret
    FROM crsp.msf
    WHERE date BETWEEN %(start)s AND %(end)s AND ret IS NOT NULL
"""

# 직전 월말 시가총액 기준 상위 30개 보통주
TOP30_SQL = """
    SELECT m.permno
    FROM crsp.msf m
    JOIN crsp.msenames n
      ON m.permno = n.permno AND m.date BETWEEN n.namedt AND n.nameendt
    WHERE m.date = (SELECT MAX(date) FROM crsp.msf WHERE date < %(month)s)
      AND n.shrcd IN (10, 11) AND n.exchcd IN (1, 2, 3)
      AND m.prc <> 0 AND m.shrout > 0
    ORDER BY ABS(m.prc) * m.shrout DESC
    LIMIT 30
"""


def famafrench(name, start):
    ff = pdr.DataReader(name, "famafrench", start=start, end=END)[0] / 100
    ff.index = ff.index.to_timestamp()
    ff.columns = [c.strip().lower().replace("mkt-rf", "mkt") for c in ff.columns]
    return ff.drop(columns="rf").rename_axis("date")


def macro(start):
    ue = pdr.DataReader("UNRATE", "fred", start=start, end=END)["UNRATE"].ffill()
    cs = pdr.DataReader("UMCSENT", "fred", start=start, end=END)["UMCSENT"]
    growth = cs.pct_change(fill_method=None).fillna(0)
    return pd.DataFrame({"unemp": ue, "cs_growth": growth}).rename_axis("date")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
    db.raw_sql(RETURNS_SQL, params={"start": START, "end": END}).to_csv("data/returns_data.csv", index=False)
    top = {
        m.strftime("%Y-%m-%d"): db.raw_sql(TOP30_SQL, params={"month": m.strftime("%Y-%m-%d")})["permno"].astype(int)
        for m in pd.date_range(UNIVERSE_START, UNIVERSE_END, freq="MS")
    }
    pd.DataFrame(top).to_csv("data/permno_data.csv", index=False)

    before = pd.Timestamp(START) - pd.DateOffset(months=1)
    famafrench("F-F_Research_Data_5_Factors_2x3", before).to_csv("data/5factors_data.csv")
    ff3 = famafrench("F-F_Research_Data_Factors", START)
    pd.concat([macro(before), ff3], axis=1).to_csv("data/factors_data.csv")
