"""Gráficos 07 (AUC no teste) e 08 (configuração padrão x ajustada), a partir de out/teste_2024_por_semente.csv."""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from style import FIG, INK2, MODEL_COLORS, OUT, plt

R = pd.read_csv(f"{OUT}/teste_2024_por_semente.csv")
MODELS = ["Isolation Forest", "LOF", "One-Class SVM"]
order = MODELS + ["Ensemble", "Regra z-score", "Aleatório"]
sel = R[R.config.isin(["ajustada", "-"])]
mean = sel.groupby("modelo")[["AUC_sint", "AUC_glosa"]].mean().loc[order]
std = sel.groupby("modelo")[["AUC_sint", "AUC_glosa"]].std().loc[order]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, met, title in ((axes[0], "AUC_sint", "Anomalias sintéticas"), (axes[1], "AUC_glosa", "Glosa relevante (rótulo real)")):
    y = np.arange(len(order))[::-1]
    ax.barh(y, mean[met], xerr=std[met], color=[MODEL_COLORS[o] for o in order], height=0.6,
            error_kw=dict(ecolor=INK2, capsize=3, lw=1))
    for yi, v in zip(y, mean[met]):
        ax.text(v + 0.02, yi, f"{v:.3f}", va="center", fontsize=9, color=INK2)
    ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
    ax.text(0.505, len(order) - 0.45, "acaso = 0,5", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.08); ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_title(title, loc="left"); ax.set_xlabel("ROC-AUC (média ± dp, 5 sementes)")
axes[1].set_yticklabels([])
fig.suptitle("Teste 2024: o Isolation Forest lidera na glosa real; o ensemble, nas sintéticas",
             fontweight="bold", x=0.02, ha="left", y=1.02)
fig.tight_layout()
fig.savefig(f"{FIG}/07_auc_teste.png"); plt.close(fig)

cfg = R[R.modelo.isin(MODELS)].groupby(["modelo", "config"])[["AUC_sint", "AUC_glosa"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, met, title in ((axes[0], "AUC_sint", "Anomalias sintéticas"), (axes[1], "AUC_glosa", "Glosa relevante")):
    x = np.arange(len(MODELS)); w = 0.36
    for j, (c, alpha) in enumerate((("padrão", 0.4), ("ajustada", 1.0))):
        v = [cfg.loc[(m, c), met] for m in MODELS]
        ax.bar(x + (j - .5) * w, v, w - 0.04, color=[MODEL_COLORS[m] for m in MODELS], alpha=alpha)
        for xi, vi in zip(x + (j - .5) * w, v):
            ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color=INK2, lw=.8, ls="--")
    ax.set_title(title, loc="left"); ax.set_ylabel("ROC-AUC (média de 5 sementes)")
axes[0].legend(handles=[Patch(color="#8a8984", alpha=0.4, label="config. padrão (scikit-learn)"),
                        Patch(color="#8a8984", label="config. ajustada (CV temporal)")],
               loc="lower left", fontsize=8)
fig.suptitle("O ajuste ganha muito no LOF e no IF; no OC-SVM troca glosa por sintéticas",
             fontweight="bold", x=0.02, ha="left", y=1.02)
fig.tight_layout()
fig.savefig(f"{FIG}/08_padrao_vs_ajustada.png"); plt.close(fig)
