"""팩터 모형으로 공분산을 추정하고 최소분산 비중을 구한다."""
import cvxpy as cp
import numpy as np


def estimate(returns, factors, rf=None):
    """종목별 OLS로 베타(B), 팩터 공분산(F), 잔차 분산(D), 표본 공분산(S)을 추정한다.

    returns: 월 x 종목, factors: 월 x 팩터. 관측치가 팩터 수 이하인 종목은 제외한다.
    """
    names, betas, resid_var = [], [], []
    for name in returns.columns:
        y = returns[name] if rf is None else returns[name] - rf
        data = factors.join(y.rename("r"), how="inner").dropna()
        if len(data) <= factors.shape[1]:
            continue
        X = np.column_stack([np.ones(len(data)), data[factors.columns]])
        coef, *_ = np.linalg.lstsq(X, data["r"].to_numpy(), rcond=None)
        resid = data["r"].to_numpy() - X @ coef
        names.append(name)
        betas.append(coef[1:])
        resid_var.append(resid.var(ddof=1))

    B = np.array(betas)
    F = factors.cov().to_numpy()
    D = np.diag(resid_var)
    S = returns[names].dropna().cov().to_numpy()
    return names, B, F, D, S


def estimate_pca(returns, n_factors=5):
    """추정 창의 표본 공분산에서 주성분 팩터를 뽑는다. 돌려주는 값은 estimate와 같다.

    표본 공분산과 같은 자료(모든 종목이 관측된 달)를 쓴다.
    """
    names = [n for n in returns.columns if returns[n].count() > n_factors]
    S = returns[names].dropna().cov().to_numpy()
    values, vectors = np.linalg.eigh(S)
    B = vectors[:, -n_factors:]
    F = np.diag(values[-n_factors:])
    D = np.diag(np.diag(S - B @ F @ B.T).clip(min=0))
    return names, B, F, D, S


def factor_covariance(B, F, D, lam):
    """Sigma(lambda) = B F B' + lambda D"""
    return B @ F @ B.T + lam * D


def min_variance(cov):
    """공매도 없는 최소분산 비중 (합 = 1, w >= 0)"""
    w = cp.Variable(cov.shape[0])
    risk = cp.quad_form(w, cp.psd_wrap((cov + cov.T) / 2))
    cp.Problem(cp.Minimize(risk), [cp.sum(w) == 1, w >= 0]).solve()
    if w.value is None:
        raise RuntimeError("최적화에 실패했습니다")
    return w.value
