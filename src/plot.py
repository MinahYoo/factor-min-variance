"""results/의 표로 lambda별 위험 지표 그림을 그린다."""
import matplotlib.pyplot as plt
import pandas as pd

MODELS = {
    "us-3plus2": ("3+2 factor", "#2a78d6"),
    "us-ff5": ("Fama-French 5", "#eb6834"),
    "us-pca": ("PCA 5", "#1baf7a"),
}
PANELS = {"ann_vol": "Annual volatility (%)", "cvar_95": "CVaR 95% (monthly, %)", "sharpe": "Sharpe ratio"}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (col, title) in zip(axes, PANELS.items()):
    scale = 1 if col == "sharpe" else 100
    for name, (label, color) in MODELS.items():
        t = pd.read_csv(f"results/{name}.csv", index_col="strategy")[col] * scale
        lam = t.drop(["equal", "min_var"])
        ax.plot(lam.index.astype(float), lam, color=color, lw=2, marker="o", ms=4, label=label)
    ax.axhline(t["min_var"], color="#52514e", lw=1.5, ls="--", label="Sample covariance")
    ax.axhline(t["equal"], color="#a3a29c", lw=1.5, ls=":", label="Equal weight")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("λ")
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("figures/us_lambda.png", dpi=200)
