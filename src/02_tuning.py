"""Ajuste de hiperparâmetros com validação cruzada temporal em 2023.

Folds (mês de competência): treina nos meses anteriores, valida no bloco seguinte.
  F1: treino jan-jun -> validação jul-ago
  F2: treino jan-ago -> validação set-out
  F3: treino jan-out -> validação nov-dez
Em cada fold: estatísticas de contexto + escalonador ajustados só no treino;
validação recebe 1% de anomalias sintéticas (semente diferente por fold).
Critério de seleção: média de ROC-AUC (sintéticas) e ROC-AUC (glosa relevante).
"""
import json
import time

import numpy as np
import pandas as pd

from common import build_matrices, clean, evaluate, inject_anomalies, load_year
from models import GRIDS, fit_score, zscore_rule
from style import OUT

df, _ = clean(load_year(2023))
FOLDS = [((1, 6), (7, 8)), ((1, 8), (9, 10)), ((1, 10), (11, 12))]

rows = []
for fi, ((a, b), (c, d)) in enumerate(FOLDS, start=1):
    tr = df[df.numMes.between(a, b)].reset_index(drop=True)
    va = df[df.numMes.between(c, d)].reset_index(drop=True)
    va = inject_anomalies(va, frac=0.01, seed=100 + fi)
    (Xtr, Xva), (_, Rva), _, _ = build_matrices(tr, [va])
    print(f"Fold {fi}: treino={len(tr)} validação={len(va)} (sint={va.sintetica.sum()})", flush=True)
    m = evaluate(va, zscore_rule(Rva))
    rows.append(dict(fold=fi, modelo="Regra z-score", config="-", seg=0, **m))
    for name, grid in GRIDS.items():
        for p in grid:
            t = time.time()
            s = fit_score(name, p, Xtr, Xva, seed=fi)
            m = evaluate(va, s)
            rows.append(dict(fold=fi, modelo=name, config=json.dumps(p), seg=round(time.time() - t, 1), **m))
            print(f"  {name:17s} {p} AUCs={m['AUC_sint']:.3f} AUCg={m['AUC_glosa']:.3f} ({rows[-1]['seg']}s)", flush=True)

res = pd.DataFrame(rows)
res["objetivo"] = (res["AUC_sint"] + res["AUC_glosa"]) / 2
res.to_csv(f"{OUT}/tuning_folds.csv", index=False)

agg = (res.groupby(["modelo", "config"])
       .agg(objetivo=("objetivo", "mean"), objetivo_dp=("objetivo", "std"),
            AUC_sint=("AUC_sint", "mean"), AP_sint=("AP_sint", "mean"),
            AUC_glosa=("AUC_glosa", "mean"), AP_glosa=("AP_glosa", "mean"),
            Lift1_glosa=("Lift1_glosa", "mean"), seg=("seg", "mean"))
       .reset_index().sort_values(["modelo", "objetivo"], ascending=[True, False]))
agg.to_csv(f"{OUT}/tuning_resumo.csv", index=False)
best = {m: json.loads(g.iloc[0]["config"]) for m, g in agg.groupby("modelo") if m != "Regra z-score"}
json.dump(best, open(f"{OUT}/melhores_configs.json", "w"), indent=2)
print(agg.round(4).to_string())
print("MELHORES:", best)
