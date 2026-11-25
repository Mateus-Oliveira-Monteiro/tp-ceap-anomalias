"""Avaliação final: treino em 2023 completo, teste em 2024 (holdout temporal).

- 5 repetições de injeção de anomalias (sementes distintas) -> média e desvio
- comparação: config. padrão do scikit-learn x config. ajustada
- baseline sem ML (regra z-score) e ensemble (média dos ranks)
- estabilidade: concordância entre modelos e entre sementes
- interpretação: perfil do top 1%, importância por permutação, curva de captura
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import FEATURES, build_matrices, clean, evaluate, inject_anomalies, load_year, recall_at
from models import fit_score, rank01, zscore_rule
from style import FIG, INK2, MODEL_COLORS, OUT, plt

BEST = json.load(open(f"{OUT}/melhores_configs.json"))
DEFAULT = {  # padrões do scikit-learn (LOF: n_neighbors=20; OC-SVM: nu=0.5)
    "Isolation Forest": dict(n_estimators=100, max_samples="auto", max_features=1.0),
    "LOF": dict(n_neighbors=20, metric="minkowski"),
    "One-Class SVM": dict(nu=0.5, gamma="scale"),
}
MODELS = list(BEST)
SEEDS = [1, 2, 3, 4, 5]

train, _ = clean(load_year(2023))
test0, _ = clean(load_year(2024))
res, per_type, scores_by_seed = [], [], {}

for sd in SEEDS:
    test = inject_anomalies(test0, frac=0.01, seed=sd)
    (Xtr, Xte), (_, Rte), _, _ = build_matrices(train, [test])
    syn = test["sintetica"].to_numpy()
    S = {}
    for m in MODELS:
        S[m] = fit_score(m, BEST[m], Xtr, Xte, seed=sd)
        sdef = fit_score(m, DEFAULT[m], Xtr, Xte, seed=sd)
        res.append(dict(seed=sd, modelo=m, config="ajustada", **evaluate(test, S[m])))
        res.append(dict(seed=sd, modelo=m, config="padrão", **evaluate(test, sdef)))
    S["Ensemble"] = np.mean([rank01(S[m]) for m in MODELS], axis=0)
    S["Regra z-score"] = zscore_rule(Rte)
    S["Aleatório"] = np.random.default_rng(sd).random(len(test))
    for m in ["Ensemble", "Regra z-score", "Aleatório"]:
        res.append(dict(seed=sd, modelo=m, config="-", **evaluate(test, S[m])))
    for m, s in S.items():
        for t in sorted(test.loc[syn == 1, "tipo_sintetica"].unique()):
            mask = (syn == 0) | (test["tipo_sintetica"] == t).to_numpy()
            y = syn[mask]
            per_type.append(dict(seed=sd, modelo=m, tipo=t, Rec5=recall_at(y, s[mask], 0.05),
                                 Rec1=recall_at(y, s[mask], 0.01)))
    orig = syn == 0
    scores_by_seed[sd] = {m: s[orig] for m, s in S.items()}
    print("semente", sd, "ok", flush=True)

R = pd.DataFrame(res)
R.to_csv(f"{OUT}/teste_2024_por_semente.csv", index=False)
metrics = ["AUC_sint", "AP_sint", "Rec1_sint", "Rec5_sint", "AUC_glosa", "AP_glosa", "Lift1_glosa", "Lift5_glosa"]
T = R.groupby(["modelo", "config"])[metrics].agg(["mean", "std"])
T.to_csv(f"{OUT}/teste_2024_resumo.csv")
PT = pd.DataFrame(per_type).groupby(["modelo", "tipo"])[["Rec1", "Rec5"]].mean().unstack()
PT.to_csv(f"{OUT}/teste_2024_recall_por_tipo.csv")
print(T.round(3).to_string()); print(PT.round(3).to_string())

# ------------------------------------------------ estabilidade
S1 = scores_by_seed[1]
names = MODELS + ["Ensemble", "Regra z-score"]
n = len(S1[MODELS[0]]); k = int(0.01 * n)
top = {m: set(np.argsort(-S1[m])[:k]) for m in names}
sp = pd.DataFrame([[spearmanr(S1[a], S1[b])[0] for b in names] for a in names], index=names, columns=names)
jac = pd.DataFrame([[len(top[a] & top[b]) / len(top[a] | top[b]) for b in names] for a in names],
                   index=names, columns=names)
sp.round(3).to_csv(f"{OUT}/estab_spearman_modelos.csv"); jac.round(3).to_csv(f"{OUT}/estab_jaccard_top1_modelos.csv")
seed_stab = {}
for m in MODELS:
    tops = [set(np.argsort(-scores_by_seed[sd][m])[:k]) for sd in SEEDS]
    js = [len(tops[i] & tops[j]) / len(tops[i] | tops[j]) for i in range(5) for j in range(i + 1, 5)]
    seed_stab[m] = dict(jaccard_top1_medio=round(float(np.mean(js)), 3),
                        jaccard_top1_min=round(float(np.min(js)), 3))
json.dump(seed_stab, open(f"{OUT}/estab_sementes.json", "w"), indent=2)
print(sp.round(2)); print(jac.round(2)); print(seed_stab)

# ------------------------------------------------ escolha do melhor e interpretação
summ = R[R.config.isin(["ajustada", "-"])].groupby("modelo")[["AUC_sint", "AUC_glosa", "AP_sint"]].mean()
summ["objetivo"] = (summ["AUC_sint"] + summ["AUC_glosa"]) / 2
best_model = summ.drop(index=["Aleatório", "Regra z-score", "Ensemble"]).objetivo.idxmax()
print("Melhor modelo individual:", best_model)

(Xtr, Xte), (_, Rte), _, _ = build_matrices(train, [test0])
s_best = fit_score(best_model, BEST[best_model], Xtr, Xte, seed=1)
s_ens = np.mean([rank01(fit_score(m, BEST[m], Xtr, Xte, seed=1)) for m in MODELS], axis=0)

# importância por permutação (1 - Spearman entre score original e score com coluna embaralhada)
rng = np.random.default_rng(0)
sub = rng.choice(len(Xte), 40000, replace=False)
base = s_best[sub]
imp = {}
for j, f in enumerate(FEATURES):
    Xp = Xte[sub].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
    imp[f] = 1 - spearmanr(base, fit_score(best_model, BEST[best_model], Xtr, Xp, seed=1))[0]
imp = pd.Series(imp).sort_values(ascending=False)
imp.round(4).to_csv(f"{OUT}/importancia_permutacao.csv", header=["importancia"])
print(imp.round(3).head(12))

# perfil top 1% x restante
topm = np.zeros(len(test0), bool); topm[np.argsort(-s_best)[:k]] = True
prof = pd.DataFrame({"top1%": Rte[topm].mean(), "restante": Rte[~topm].mean()})
prof.round(3).to_csv(f"{OUT}/perfil_top1.csv")
cat_mix = pd.DataFrame({"top1%": test0.loc[topm, "cat"].value_counts(normalize=True),
                        "base": test0["cat"].value_counts(normalize=True)}).fillna(0)
cat_mix.round(4).to_csv(f"{OUT}/categorias_top1.csv")

# justificativas legíveis para a fila de auditoria
def motivos(r):
    m = []
    if r.z_dep_cat >= 3: m.append("valor muito acima do histórico do deputado na categoria")
    if r.z_cat >= 3: m.append("valor muito acima do típico da categoria")
    if r.forn_novo == 1 and r.conc_forn_dep >= 0.99: m.append("fornecedor novo e exclusivo deste deputado")
    elif r.forn_novo == 1: m.append("fornecedor sem histórico em 2023")
    if r.n_dup_log > 0: m.append("possível documento duplicado")
    if r.pessoa_fisica == 1: m.append("fornecedor pessoa física")
    if r.recibo == 1: m.append("comprovante tipo recibo")
    if r.defasagem_meses >= 2: m.append("emissão distante do mês de competência")
    if r.dep_share_forn >= 0.3: m.append("fornecedor concentra ≥30% do gasto do deputado")
    return "; ".join(m) or "combinação atípica de atributos"

cols = ["ideDocumento", "urlDocumento", "txNomeParlamentar", "sgPartido", "sgUF", "txtDescricao",
        "txtFornecedor", "txtCNPJCPF", "datEmissao", "vlrDocumento", "vlrGlosa"]
fila = test0.loc[topm, cols].copy()
fila["score_" + best_model.replace(" ", "_")] = s_best[topm]
fila["rank_ensemble"] = s_ens[topm]
fila["motivos"] = Rte[topm].apply(motivos, axis=1).values
fila = fila.sort_values(fila.columns[-3], ascending=False)
fila.to_csv(f"{OUT}/fila_auditoria_top1pct_2024.csv", index=False, encoding="utf-8-sig")
motivo_freq = (fila["motivos"].str.split("; ").explode().value_counts(normalize=True) * 100).round(1)
motivo_freq.to_csv(f"{OUT}/motivos_top1.csv", header=["pct_docs"])
print(motivo_freq)

# curva de captura de valor glosado
cap = {}
yv = test0["vlrGlosa"].where(test0["glosa_relevante"] == 1, 0).to_numpy()
grid = np.linspace(0, 0.2, 81)
for m, s in {**{x: scores_by_seed[1][x] for x in names}, "Aleatório": scores_by_seed[1]["Aleatório"]}.items():
    o = np.argsort(-s); c = np.cumsum(yv[o]) / yv.sum()
    cap[m] = [c[max(0, int(g * len(s)) - 1)] if g > 0 else 0 for g in grid]
capdf = pd.DataFrame(cap, index=grid); capdf.round(4).to_csv(f"{OUT}/curva_captura_glosa.csv")

biz = {}
for m in names:
    s = scores_by_seed[1][m]; o = np.argsort(-s)[:k]
    biz[m] = dict(docs_top1=int(k), valor_top1_mi=round(test0["vlrDocumento"].to_numpy()[o].sum() / 1e6, 2),
                  glosa_rel_capturada_pct=round(100 * yv[o].sum() / yv.sum(), 2))
json.dump(dict(best_model=best_model, negocio=biz, n_teste=int(n), total_valor_mi=round(test0.vlrDocumento.sum() / 1e6, 1)),
          open(f"{OUT}/negocio.json", "w"), indent=2, ensure_ascii=False)
print(biz)

# ------------------------------------------------ gráficos
order = ["Isolation Forest", "LOF", "One-Class SVM", "Ensemble", "Regra z-score", "Aleatório"]
mean = R[R.config.isin(["ajustada", "-"])].groupby("modelo")[metrics].mean().loc[order]
std = R[R.config.isin(["ajustada", "-"])].groupby("modelo")[metrics].std().loc[order]
# gráficos 07 e 08 (AUC e padrão x ajustada): ver 05_figuras_teste.py

PT5 = pd.DataFrame(per_type).groupby(["tipo", "modelo"])["Rec5"].mean().unstack()[order[:-1]]
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(PT5)); w = 0.16
for j, m in enumerate(PT5.columns):
    ax.bar(x + (j - 2) * w, PT5[m], w - 0.02, color=MODEL_COLORS[m], label=m)
ax.set_xticks(x); ax.set_xticklabels([t.split("_", 1)[1].replace("_", " ") for t in PT5.index])
ax.set_ylabel("Recall nos top 5%"); ax.set_ylim(0, 1.05)
ax.set_title("Quais irregularidades cada modelo encontra (recall@5%, teste 2024)")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.savefig(f"{FIG}/09_recall_por_tipo.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.2))
for m in order:
    ax.plot(100 * capdf.index, 100 * capdf[m], color=MODEL_COLORS[m], label=m,
            ls="--" if m in ("Aleatório", "Regra z-score") else "-")
ax.set_xlabel("% dos documentos revisados (ordem do score)"); ax.set_ylabel("% do valor de glosa relevante encontrado")
ax.set_title("Curva de captura: quanto da glosa a fila de auditoria encontra")
ax.legend(fontsize=8)
fig.savefig(f"{FIG}/10_curva_captura.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5))
im = ax.imshow(jac.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.grid(False)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{jac.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if jac.values[i, j] > 0.6 else "#0b0b0b")
fig.colorbar(im, ax=ax, shrink=.8, label="Jaccard")
ax.set_title("Sobreposição dos top 1% entre métodos")
fig.savefig(f"{FIG}/11_jaccard_top1.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
top12 = imp.head(12)[::-1]
ax.barh(top12.index, top12.values, color=MODEL_COLORS[best_model], height=0.6)
ax.set_xlabel("1 − Spearman(score original, score com atributo embaralhado)")
ax.set_title(f"Importância por permutação — {best_model}")
fig.savefig(f"{FIG}/12_importancia.png"); plt.close(fig)

cm = cat_mix.sort_values("base")
fig, ax = plt.subplots(figsize=(7, 4.2)); y = np.arange(len(cm))
ax.barh(y - 0.18, 100 * cm["base"], 0.34, color="#c3c2b7", label="Base inteira")
ax.barh(y + 0.18, 100 * cm["top1%"], 0.34, color=MODEL_COLORS[best_model], label=f"Top 1% ({best_model})")
ax.set_yticks(y); ax.set_yticklabels(cm.index); ax.set_xlabel("% dos documentos")
ax.set_title("Composição por categoria: top 1% × base"); ax.legend(fontsize=8)
fig.savefig(f"{FIG}/13_categorias_top1.png"); plt.close(fig)
print("fim")
