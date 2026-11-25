"""Gráfico de sensibilidade aos hiperparâmetros (validação cruzada temporal, 2023)."""
import json

import pandas as pd

from style import FIG, INK2, MODEL_COLORS, OUT, plt

agg = pd.read_csv(f"{OUT}/tuning_resumo.csv")
base = agg[agg.modelo == "Regra z-score"]["objetivo"].item()
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True)
for ax, m in zip(axes, ["Isolation Forest", "LOF", "One-Class SVM"]):
    g = agg[agg.modelo == m].sort_values("objetivo")
    lab = [", ".join(f"{k}={v}" for k, v in json.loads(c).items()) for c in g.config]
    lab = [l.replace("n_estimators", "árv").replace("max_samples", "amostra").replace("max_features", "feat")
            .replace("n_neighbors", "k").replace("metric=", "").replace("gamma", "γ").replace("nu", "ν") for l in lab]
    ax.errorbar(g.objetivo, range(len(g)), xerr=g.objetivo_dp, fmt="o", color=MODEL_COLORS[m],
                ecolor=INK2, elinewidth=0.8, capsize=2, markersize=6)
    ax.set_ylim(-1.3, len(g) - 0.5); ax.set_yticks(range(len(g))); ax.set_yticklabels(lab, fontsize=7)
    ax.axvline(base, color=INK2, ls="--", lw=0.8)
    ax.text(base, -0.9, " regra z-score", fontsize=7, color=INK2)
    ax.set_title(m); ax.set_xlabel("Objetivo = média(AUC sint., AUC glosa)")
fig.suptitle("Sensibilidade aos hiperparâmetros (média ± dp em 3 folds temporais de 2023)", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIG}/06_sensibilidade_hiperparametros.png"); plt.close(fig)
