"""Definição dos modelos e grades de hiperparâmetros.
Convenção: score maior = mais anômalo."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from common import FEATURES, SEED

# tamanhos de subamostra de treino (LOF e OC-SVM têm custo superlinear em n)
N_LOF = 30000
N_SVM = 12000

GRIDS = {
    "Isolation Forest": [
        dict(n_estimators=n, max_samples=m, max_features=f)
        for n in (100, 300) for m in (256, 4096, 16384) for f in (0.5, 1.0)
    ],
    "LOF": [
        dict(n_neighbors=k, metric=mt)
        for k in (10, 35, 100, 200) for mt in ("euclidean", "manhattan")
    ],
    "One-Class SVM": [
        dict(nu=nu, gamma=g)
        for nu in (0.01, 0.05, 0.1) for g in ("scale", 0.02, 0.2, 1.0)
    ],
}


def _sub(X, n, seed):
    if len(X) <= n:
        return X
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return X[idx]


def fit_score(name: str, params: dict, Xtr, Xev, seed: int = SEED) -> np.ndarray:
    if name == "Isolation Forest":
        m = IsolationForest(random_state=seed, n_jobs=-1, **params).fit(Xtr)
        return -m.score_samples(Xev)
    if name == "LOF":
        m = LocalOutlierFactor(novelty=True, n_jobs=-1, **params).fit(_sub(Xtr, N_LOF, seed))
        return -m.score_samples(Xev)
    if name == "One-Class SVM":
        m = OneClassSVM(kernel="rbf", cache_size=1000, **params).fit(_sub(Xtr, N_SVM, seed))
        return -m.decision_function(Xev)
    raise ValueError(name)


def zscore_rule(R) -> np.ndarray:
    """Baseline simples, sem aprendizado de máquina: o quão fora do padrão está
    o valor em relação à categoria e ao histórico do próprio deputado."""
    return np.maximum(np.abs(R["z_cat"].to_numpy()), np.abs(R["z_dep_cat"].to_numpy()))


def rank01(s: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(s) / len(s)
