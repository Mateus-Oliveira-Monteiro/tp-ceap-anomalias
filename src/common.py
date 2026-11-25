"""
Funções comuns: carga, limpeza, engenharia de atributos, injeção de anomalias
sintéticas e métricas.

Princípio anti-vazamento: tudo que é "aprendido" (medianas/MAD de referência,
estatísticas de fornecedor, escalonador, modelos) é estimado SOMENTE no
conjunto de referência (treino) e depois aplicado ao conjunto avaliado.
Os campos vlrGlosa / vlrLiquido / vlrRestituicao NUNCA entram como atributo:
são resultado da análise da Câmara e servem apenas como rótulo aproximado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA_DIR = "/mnt/user-data/uploads"
SEED = 42

NUM_COLS = [
    "log_valor", "z_cat", "z_dep_cat", "forn_freq_log", "forn_ndep_log",
    "conc_forn_dep", "defasagem_meses", "n_dup_log", "dep_share_forn",
]
BIN_COLS = [
    "forn_novo", "pessoa_fisica", "valor_redondo", "fim_de_semana",
    "data_ausente", "recibo",
]
# categorias de despesa agrupadas (as raras viram OUTRAS)
CAT_GROUPS = {
    "COMBUSTÍVEIS E LUBRIFICANTES.": "COMBUSTIVEL",
    "SERVIÇO DE TÁXI, PEDÁGIO E ESTACIONAMENTO": "TAXI_PEDAGIO",
    "MANUTENÇÃO DE ESCRITÓRIO DE APOIO À ATIVIDADE PARLAMENTAR": "ESCRITORIO",
    "DIVULGAÇÃO DA ATIVIDADE PARLAMENTAR.": "DIVULGACAO",
    "TELEFONIA": "TELEFONIA",
    "FORNECIMENTO DE ALIMENTAÇÃO DO PARLAMENTAR": "ALIMENTACAO",
    "LOCAÇÃO OU FRETAMENTO DE VEÍCULOS AUTOMOTORES": "LOCACAO_VEICULO",
    "HOSPEDAGEM ,EXCETO DO PARLAMENTAR NO DISTRITO FEDERAL.": "HOSPEDAGEM",
}
CAT_LEVELS = list(dict.fromkeys(CAT_GROUPS.values())) + ["OUTRAS"]
CAT_COLS = [f"cat_{c}" for c in CAT_LEVELS]
FEATURES = NUM_COLS + BIN_COLS + CAT_COLS
CLIP = 8.0  # limite para atributos robustos (estabilidade numérica de distâncias)


# ---------------------------------------------------------------- carga
def load_year(year: int) -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/Ano-{year}.csv", sep=";", encoding="utf-8-sig",
                     dtype=str, keep_default_na=False, na_values=[""])
    for c in ["vlrDocumento", "vlrGlosa", "vlrLiquido", "vlrRestituicao"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["numMes", "numAno", "indTipoDocumento"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["datEmissao"] = pd.to_datetime(df["datEmissao"], errors="coerce")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica o escopo do estudo e devolve um log de quantas linhas saíram."""
    log = {"inicial": len(df)}
    df = df[df["cpf"].notna()]  # remove lideranças/órgãos (não são deputados)
    log["sem_liderancas"] = len(df)
    df = df[df["txtDescricao"] != "PASSAGEM AÉREA - SIGEPA"]  # compradas pelo sistema
    log["sem_sigepa"] = len(df)
    df = df[df["vlrDocumento"] > 0]  # estornos/compensações
    log["valor_positivo"] = len(df)
    df = df.copy()
    df["vlrGlosa"] = df["vlrGlosa"].fillna(0.0)
    df["forn_id"] = df["txtCNPJCPF"].fillna("").str.replace(r"\D", "", regex=True)
    df.loc[df["forn_id"] == "", "forn_id"] = "SEM_ID"
    df["cat"] = df["txtDescricao"].map(CAT_GROUPS).fillna("OUTRAS")
    df["glosa_relevante"] = ((df["vlrGlosa"] >= 50) &
                             (df["vlrGlosa"] >= 0.10 * df["vlrDocumento"])).astype(int)
    df["glosa_qualquer"] = (df["vlrGlosa"] > 0).astype(int)
    df["sintetica"] = 0
    df["tipo_sintetica"] = ""
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------- atributos
def _robust_stats(s: pd.Series) -> tuple[float, float]:
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    return med, max(mad, 0.05)


class ContextFeatures:
    """Estima estatísticas de contexto no conjunto de referência e as aplica."""

    def fit(self, ref: pd.DataFrame) -> "ContextFeatures":
        lv = np.log1p(ref["vlrDocumento"])
        r = ref.assign(lv=lv)
        self.cat_stats = {c: _robust_stats(g["lv"]) for c, g in r.groupby("cat")}
        g = r.groupby(["nuDeputadoId", "cat"])["lv"]
        cnt = g.size()
        med = g.median()
        mad = g.apply(lambda s: max((s - s.median()).abs().median() * 1.4826, 0.05))
        ok = cnt >= 5
        self.dep_cat_med = med[ok].to_dict()
        self.dep_cat_mad = mad[ok].to_dict()
        self.forn_freq = ref["forn_id"].value_counts().to_dict()
        self.forn_ndep = ref.groupby("forn_id")["nuDeputadoId"].nunique().to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        lv = np.log1p(df["vlrDocumento"])
        X["log_valor"] = lv
        cm = df["cat"].map(lambda c: self.cat_stats.get(c, (np.nan, 1))[0])
        cs = df["cat"].map(lambda c: self.cat_stats.get(c, (np.nan, 1))[1])
        X["z_cat"] = ((lv - cm) / cs).fillna(0)
        keys = list(zip(df["nuDeputadoId"], df["cat"]))
        dm = pd.Series([self.dep_cat_med.get(k, np.nan) for k in keys], index=df.index)
        ds = pd.Series([self.dep_cat_mad.get(k, np.nan) for k in keys], index=df.index)
        X["z_dep_cat"] = ((lv - dm) / ds).fillna(X["z_cat"])  # fallback: categoria
        freq = df["forn_id"].map(self.forn_freq).fillna(0)
        X["forn_freq_log"] = np.log1p(freq)
        X["forn_ndep_log"] = np.log1p(df["forn_id"].map(self.forn_ndep).fillna(0))
        X["forn_novo"] = (freq == 0).astype(int)
        # --- contexto do próprio período (não usa rótulo; descreve a relação
        #     fornecedor-deputado no período avaliado)
        tot_forn = df.groupby("forn_id")["vlrDocumento"].transform("sum")
        tot_fd = df.groupby(["forn_id", "nuDeputadoId"])["vlrDocumento"].transform("sum")
        X["conc_forn_dep"] = tot_fd / tot_forn        # 1 = fornecedor exclusivo
        tot_dep = df.groupby("nuDeputadoId")["vlrDocumento"].transform("sum")
        X["dep_share_forn"] = tot_fd / tot_dep          # peso do fornecedor no gasto do deputado
        num = df["txtNumero"].fillna("").str.strip().str.upper()
        valid = ~num.isin(["", "0", "S/N", "SN", "S/Nº"])
        key = (df["nuDeputadoId"].astype(str) + "|" + df["forn_id"] + "|" + num
               + "|" + df["vlrDocumento"].round(2).astype(str))
        n_dup = key.map(key[valid].value_counts()).fillna(1) - 1
        X["n_dup_log"] = np.log1p(n_dup.where(valid, 0))
        X["pessoa_fisica"] = (df["forn_id"].str.len() == 11).astype(int)
        v = df["vlrDocumento"]
        X["valor_redondo"] = ((v >= 100) & (np.isclose(v % 100, 0))).astype(int)
        d = df["datEmissao"]
        X["data_ausente"] = d.isna().astype(int)
        X["fim_de_semana"] = (d.dt.dayofweek >= 5).fillna(False).astype(int)
        lag = ((df["numAno"].astype(float) - d.dt.year) * 12
               + (df["numMes"].astype(float) - d.dt.month)).abs()
        X["defasagem_meses"] = lag.fillna(0).clip(0, 12)
        X["recibo"] = (df["indTipoDocumento"] == 1).fillna(False).astype(int)
        for c in CAT_LEVELS:
            X[f"cat_{c}"] = (df["cat"] == c).astype(int)
        for c in ["z_cat", "z_dep_cat"]:
            X[c] = X[c].clip(-CLIP, CLIP)
        return X[FEATURES]


def make_scaler() -> ColumnTransformer:
    """Padroniza apenas os numéricos; binários e one-hot permanecem 0/1.
    Ajustado (fit) só no treino -> sem vazamento."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("bin", FunctionTransformer(), BIN_COLS + CAT_COLS),
    ])


def build_matrices(train: pd.DataFrame, evals: list[pd.DataFrame]):
    cf = ContextFeatures().fit(train)
    Xtr = cf.transform(train)
    sc = make_scaler().fit(Xtr)
    out = [sc.transform(Xtr)]
    raw = [Xtr]
    for e in evals:
        Xe = cf.transform(e)
        raw.append(Xe)
        out.append(sc.transform(Xe))
    return out, raw, cf, sc


# ---------------------------------------------------------------- injeção
def inject_anomalies(df: pd.DataFrame, frac: float = 0.01, seed: int = SEED) -> pd.DataFrame:
    """Acrescenta cópias perturbadas de linhas reais, com 4 padrões de irregularidade
    descritos em auditorias de cota parlamentar. O conjunto original não é alterado."""
    rng = np.random.default_rng(seed)
    n = int(len(df) * frac)
    per = n // 4
    base = df.sample(4 * per, random_state=seed).reset_index(drop=True).copy()
    parts = []
    # A) valor inflado (4x a 10x)
    a = base.iloc[:per].copy()
    a["vlrDocumento"] = (a["vlrDocumento"] * rng.uniform(4, 10, per)).round(2)
    a["tipo_sintetica"] = "A_valor_inflado"
    parts.append(a)
    # B) fornecedor fantasma: CNPJ inédito, exclusivo, valor alto e redondo
    b = base.iloc[per:2 * per].copy()
    q = df.groupby("cat")["vlrDocumento"].quantile(0.95)
    b["forn_id"] = [f"FANT{seed}{i:06d}XXXX"[:14] for i in range(per)]
    b["vlrDocumento"] = (b["cat"].map(q) * rng.uniform(1.0, 2.0, per) / 100).round() * 100
    b["vlrDocumento"] = b["vlrDocumento"].clip(lower=100)
    b["tipo_sintetica"] = "B_fornecedor_fantasma"
    parts.append(b)
    # C) nota reapresentada (duplicata exata de documento já existente)
    c = base.iloc[2 * per:3 * per].copy()
    c["tipo_sintetica"] = "C_nota_duplicada"
    parts.append(c)
    # D) recibo de pessoa física, fim de semana, valor redondo alto
    d = base.iloc[3 * per:4 * per].copy()
    d["forn_id"] = [f"{rng.integers(10**10, 10**11)}" for _ in range(per)]
    d["indTipoDocumento"] = pd.array([1] * per, dtype="Int64")
    first = pd.to_datetime(dict(year=d["numAno"].astype(int), month=d["numMes"].astype(int), day=1))
    to_sat = pd.to_timedelta((5 - first.dt.dayofweek) % 7, unit="D")
    weeks = pd.to_timedelta(7 * rng.integers(0, 4, per), unit="D")
    d["datEmissao"] = first + to_sat + weeks  # um sábado dentro do mês de competência
    d["vlrDocumento"] = (rng.uniform(1500, 6000, per) / 100).round() * 100
    d["tipo_sintetica"] = "D_recibo_pf_fds"
    parts.append(d)
    inj = pd.concat(parts, ignore_index=True)
    inj["sintetica"] = 1
    inj["glosa_relevante"] = 0
    inj["glosa_qualquer"] = 0
    inj["ideDocumento"] = "SINT_" + inj.index.astype(str)
    return pd.concat([df, inj], ignore_index=True)


# ---------------------------------------------------------------- métricas
def precision_at(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    k = max(1, int(len(s) * frac))
    idx = np.argsort(-s)[:k]
    return float(np.mean(y[idx]))


def recall_at(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    k = max(1, int(len(s) * frac))
    idx = np.argsort(-s)[:k]
    return float(y[idx].sum() / max(1, y.sum()))


def evaluate(df: pd.DataFrame, s: np.ndarray) -> dict:
    """df contém originais + sintéticas. Métrica sintética: sintéticas vs originais.
    Métrica glosa: só nas originais (sintéticas não têm rótulo real)."""
    syn = df["sintetica"].to_numpy()
    orig = syn == 0
    yg = df.loc[orig, "glosa_relevante"].to_numpy()
    sg = s[orig]
    return {
        "AUC_sint": roc_auc_score(syn, s),
        "AP_sint": average_precision_score(syn, s),
        "Rec1_sint": recall_at(syn, s, 0.01),
        "Rec5_sint": recall_at(syn, s, 0.05),
        "AUC_glosa": roc_auc_score(yg, sg),
        "AP_glosa": average_precision_score(yg, sg),
        "Lift1_glosa": precision_at(yg, sg, 0.01) / yg.mean(),
        "Lift5_glosa": precision_at(yg, sg, 0.05) / yg.mean(),
    }
