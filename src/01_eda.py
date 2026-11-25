"""Análise exploratória: ausentes, distribuições, glosas, escopo."""
import json

import numpy as np
import pandas as pd

from common import clean, load_year, ContextFeatures, CAT_LEVELS
from style import FIG, OUT, SEQ, INK2, plt

raw = {y: load_year(y) for y in (2023, 2024)}
res = {}

# --- 1. diagnóstico de ausentes (base bruta 2024)
miss = (raw[2024].isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
miss.round(2).to_csv(f"{OUT}/ausentes_2024.csv", header=["pct_ausente"])
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(miss.index[::-1], miss.values[::-1], color=SEQ, height=0.6)
for i, v in enumerate(miss.values[::-1]):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
ax.set_xlabel("% de linhas ausentes")
ax.set_title("Valores ausentes por coluna (base bruta 2024)")
ax.set_xlim(0, 112)
fig.savefig(f"{FIG}/01_ausentes.png"); plt.close(fig)

# --- 2. escopo / limpeza
dfs, logs = {}, {}
for y in (2023, 2024):
    dfs[y], logs[y] = clean(raw[y])
res["limpeza"] = logs
neg = raw[2024][raw[2024]["vlrDocumento"] <= 0]
res["negativos_2024_por_categoria"] = neg["txtDescricao"].value_counts().to_dict()
sig = raw[2024][raw[2024]["txtDescricao"] == "PASSAGEM AÉREA - SIGEPA"]
res["sigepa_2024"] = {"linhas": len(sig), "com_glosa": int((sig["vlrGlosa"] > 0).sum())}

df = dfs[2024]
res["n_deputados"] = {y: int(dfs[y]["nuDeputadoId"].nunique()) for y in dfs}
res["n_fornecedores"] = {y: int(dfs[y]["forn_id"].nunique()) for y in dfs}
res["valor_total_mi"] = {y: round(dfs[y]["vlrDocumento"].sum() / 1e6, 1) for y in dfs}
res["glosa_qualquer_pct"] = {y: round(100 * dfs[y]["glosa_qualquer"].mean(), 2) for y in dfs}
res["glosa_relevante_pct"] = {y: round(100 * dfs[y]["glosa_relevante"].mean(), 2) for y in dfs}
res["glosa_relevante_n"] = {y: int(dfs[y]["glosa_relevante"].sum()) for y in dfs}
res["glosa_mediana_reais"] = round(float(df.loc[df.vlrGlosa > 0, "vlrGlosa"].median()), 2)
res["valor_desc"] = df["vlrDocumento"].describe().round(2).to_dict()

# --- 3. outliers de valor (IQR em log por categoria) - diagnóstico, não remoção
lv = np.log1p(df["vlrDocumento"])
q1 = lv.groupby(df["cat"]).transform(lambda s: s.quantile(.25))
q3 = lv.groupby(df["cat"]).transform(lambda s: s.quantile(.75))
out_iqr = (lv > q3 + 1.5 * (q3 - q1)) | (lv < q1 - 1.5 * (q3 - q1))
res["outliers_iqr_pct"] = round(100 * out_iqr.mean(), 2)
res["glosa_rel_em_outliers_pct"] = round(100 * df.loc[out_iqr, "glosa_relevante"].mean(), 2)
res["glosa_rel_fora_outliers_pct"] = round(100 * df.loc[~out_iqr, "glosa_relevante"].mean(), 2)

# --- 4. distribuição do valor por categoria (boxplot em log)
order = df.groupby("cat")["vlrDocumento"].median().sort_values().index
fig, ax = plt.subplots(figsize=(8, 4.5))
data = [np.log10(df.loc[df.cat == c, "vlrDocumento"]) for c in order]
bp = ax.boxplot(data, orientation="horizontal", tick_labels=order, widths=0.55, patch_artist=True,
                flierprops=dict(marker=".", markersize=2, markeredgecolor="#c3c2b7", alpha=.4),
                medianprops=dict(color="#0b0b0b"), boxprops=dict(facecolor="#cfe0f5", edgecolor=SEQ),
                whiskerprops=dict(color=SEQ), capprops=dict(color=SEQ))
ax.set_xticks(range(0, 6)); ax.set_xticklabels(["R$1", "R$10", "R$100", "R$1 mil", "R$10 mil", "R$100 mil"])
ax.set_title("Valor do documento por categoria (2024, escala log)")
fig.savefig(f"{FIG}/02_valor_por_categoria.png"); plt.close(fig)

# --- 5. taxa de glosa relevante por categoria
g = df.groupby("cat").agg(n=("glosa_relevante", "size"), taxa=("glosa_relevante", "mean"),
                          valor_glosado=("vlrGlosa", "sum")).sort_values("taxa")
g.to_csv(f"{OUT}/glosa_por_categoria_2024.csv")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(g.index, 100 * g["taxa"], color=SEQ, height=0.6)
for i, (t, n) in enumerate(zip(g["taxa"], g["n"])):
    ax.text(100 * t + 0.05, i, f"{100*t:.2f}%  (n={n:,})".replace(",", "."), va="center", fontsize=8, color=INK2)
ax.set_xlabel("% de documentos com glosa relevante")
ax.set_xlim(0, 100 * g["taxa"].max() * 1.6)
ax.set_title("Glosa relevante por categoria (2024)")
fig.savefig(f"{FIG}/03_glosa_por_categoria.png"); plt.close(fig)

# --- 6. documentos por mês (sazonalidade e comparação de anos)
fig, ax = plt.subplots(figsize=(7, 3.6))
for y, col in ((2023, "#8a8984"), (2024, SEQ)):
    m = dfs[y].groupby("numMes").size()
    ax.plot(m.index.astype(int), m.values, color=col, marker="o", markersize=4, label=str(y))
ax.set_xticks(range(1, 13)); ax.set_xlabel("Mês de competência"); ax.set_ylabel("Documentos")
ax.set_title("Documentos por mês"); ax.legend()
fig.savefig(f"{FIG}/04_docs_por_mes.png"); plt.close(fig)

# --- 7. estatística descritiva dos atributos construídos (fit em 2023 -> 2024)
X = ContextFeatures().fit(dfs[2023]).transform(df)
desc = X.describe().T[["mean", "std", "min", "50%", "max"]].round(3)
desc.to_csv(f"{OUT}/atributos_desc_2024.csv")
res["pct_forn_novo_2024"] = round(100 * X["forn_novo"].mean(), 2)
res["pct_dup_2024"] = round(100 * (X["n_dup_log"] > 0).mean(), 2)
res["pct_fds_2024"] = round(100 * X["fim_de_semana"].mean(), 2)
res["pct_pf_2024"] = round(100 * X["pessoa_fisica"].mean(), 2)

# taxa de glosa por atributo binário (evidência de que carregam sinal)
sig = {}
for c in ["forn_novo", "pessoa_fisica", "valor_redondo", "fim_de_semana", "data_ausente", "recibo"]:
    sig[c] = {"com": round(100 * df.loc[X[c] == 1, "glosa_relevante"].mean(), 2),
              "sem": round(100 * df.loc[X[c] == 0, "glosa_relevante"].mean(), 2),
              "pct_linhas": round(100 * X[c].mean(), 2)}
sig["duplicada"] = {"com": round(100 * df.loc[X.n_dup_log > 0, "glosa_relevante"].mean(), 2),
                    "sem": round(100 * df.loc[X.n_dup_log == 0, "glosa_relevante"].mean(), 2),
                    "pct_linhas": res["pct_dup_2024"]}
res["glosa_por_atributo"] = sig

corr = X.drop(columns=[f"cat_{c}" for c in CAT_LEVELS]).corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
ax.grid(False); fig.colorbar(im, ax=ax, shrink=.8, label="Correlação de Pearson")
ax.set_title("Correlação entre atributos (2024)")
fig.savefig(f"{FIG}/05_correlacao.png"); plt.close(fig)

json.dump(res, open(f"{OUT}/eda.json", "w"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
