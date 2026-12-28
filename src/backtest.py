"""월간 리밸런싱 백테스트와 성과 지표."""
import numpy as np
import pandas as pd

from portfolio import estimate, estimate_pca, factor_covariance, min_variance

LAMBDAS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 1.5, 2, 3, 4]


def backtest(returns, factors, universe, lookback, lambdas=LAMBDAS, rf=None):
    """매월 t까지의 자료로 비중을 정하고 t+1월 수익률로 평가한다.

    returns: 월 x 종목 수익률, universe: {월: 종목 목록}
    추정 창의 절반 이상 수익률이 있는 종목만 쓴다. 갓 상장한 종목이 하나라도 있으면
    모든 종목이 관측된 달이 몇 개 남지 않아 표본 공분산이 무너지기 때문이다.
    factors가 None이면 추정 창에서 뽑은 주성분을 팩터로 쓴다.
    돌려주는 값은 (월 x 전략) 수익률과 HHI. 전략 이름은 equal, min_var, 또는 lambda 값이다.
    """
    ret_rows, hhi_rows = {}, {}
    for t, names in universe.items():
        start = t - pd.DateOffset(months=lookback)
        names = [n for n in names if n in returns.columns]
        window = returns.loc[start:t, names]
        window = window.loc[:, window.count() >= lookback / 2]
        if factors is None:
            names, B, F, D, S = estimate_pca(window)
        else:
            names, B, F, D, S = estimate(window, factors.loc[start:t], rf)

        # 다음 달 수익률이 없는 종목은 뺀다
        nxt = returns.loc[t + pd.DateOffset(months=1), names].to_numpy()
        ok = ~np.isnan(nxt)
        B, D, S, nxt = B[ok], D[np.ix_(ok, ok)], S[np.ix_(ok, ok)], nxt[ok]

        weights = {"equal": np.full(len(nxt), 1 / len(nxt)), "min_var": min_variance(S)}
        for lam in lambdas:
            weights[lam] = min_variance(factor_covariance(B, F, D, lam))
        ret_rows[t] = {k: w @ nxt for k, w in weights.items()}
        hhi_rows[t] = {k: w @ w for k, w in weights.items()}
    return pd.DataFrame(ret_rows).T, pd.DataFrame(hhi_rows).T


def cvar(r, level=0.95):
    """하위 5% 수익률의 평균"""
    r = np.sort(r)
    return r[: int(np.floor((1 - level) * len(r))) + 1].mean()


def performance(ret, hhi):
    wealth = (1 + ret).cumprod()
    peak = wealth.cummax().clip(lower=1)
    return pd.DataFrame({
        "ann_return": wealth.iloc[-1] ** (12 / len(ret)) - 1,
        "ann_vol": ret.std() * np.sqrt(12),
        "sharpe": ret.mean() / ret.std() * np.sqrt(12),
        "max_drawdown": (wealth / peak - 1).min(),
        "hhi": hhi.mean(),
        "cvar_95": ret.apply(lambda r: cvar(r.to_numpy())),
    }).rename_axis("strategy")
