# 🏛️ Anomaly detection in Brazilian congressional expense reimbursements (CEAP)

**Unsupervised** anomaly detection over **every expense document of the CEAP (Cota para o Exercício da Atividade Parlamentar — the expense allowance of Brazil's federal deputies) for 2023 and 2024**, using the Chamber of Deputies' open data. The goal is to **prioritize auditing**: produce a queue with the 1% most atypical documents, each with the reason for the alert.

Models compared: **Isolation Forest**, **Local Outlier Factor** and **One-Class SVM**. A z-score rule and an ensemble serve as baselines.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Open data](https://img.shields.io/badge/data-Chamber%20of%20Deputies-2e7d32)

> ⚠️ An alert flags a **statistically atypical** document that deserves a check. It does **not** indicate wrongdoing.

## Results (test on 2024, mean of 5 seeds)

| Model | AUC (synthetic anomalies) | Recall in top 1% | Disallowance lift in top 1% |
|---|:---:|:---:|:---:|
| **Isolation Forest** (tuned) | 0.896 | **30.0%** | **2.60×** |
| One-Class SVM (tuned) | 0.910 | 25.7% | 2.53× |
| LOF (tuned) | 0.890 | 19.1% | 0.62× |
| Ensemble | **0.940** | 29.7% | 1.97× |
| Random (baseline) | 0.494 | 0.9% | 0.99× |

**Practical impact of the best model (Isolation Forest):** of the **174,669** documents from 2024 (R$ 215.2 million), the audit queue of **1,746 documents (1%)** accounts for **R$ 13.4 million** and **14.5% of all amounts disallowed** ("glosas") by the Chamber.

<p align="center">
  <img src="fig/07_auc_teste.png" width="48%" alt="Test AUC">
  <img src="fig/10_curva_captura.png" width="48%" alt="Disallowance capture curve">
</p>
<p align="center">
  <img src="fig/12_importancia.png" width="60%" alt="Permutation feature importance">
</p>

*(Chart labels are in Portuguese.)*

## Methodology

```mermaid
flowchart LR
    A[(CEAP 2023 and 2024<br/>dadosabertos.camara.leg.br)] --> B[01_eda<br/>missing · outliers · disallowances]
    B --> C[Leak-free features<br/>common.py]
    C --> D[Injection of labeled<br/>synthetic anomalies]
    D --> E[02_tuning<br/>3 temporal folds in 2023<br/>expanding window]
    E --> F[03_evaluate<br/>train 2023 → test 2024<br/>5 seeds]
    F --> G[Default × tuned<br/>stability · importance]
    G --> H[[Audit queue<br/>top 1% + reason]]
```

- **Two ways of evaluating:** injected **synthetic** anomalies (labeled, enabling AUC and recall) and the Chamber's **real disallowances** (a proxy for problems, measured as lift).
- **Temporal validation:** tuning only on 2023 and testing on 2024, never looking at the future.
- **Stability:** agreement between seeds and between models (Jaccard and Spearman), in `fig/11_jaccard_top1.png`.

## Data
Download and unzip into a folder (default: `/mnt/user-data/uploads`; change `DATA_DIR` in `src/common.py`):
- https://www.camara.leg.br/cotas/Ano-2023.csv.zip
- https://www.camara.leg.br/cotas/Ano-2024.csv.zip

Source: https://dadosabertos.camara.leg.br/ (Cota Parlamentar).

## Requirements
Python ≥ 3.10, pandas, numpy, scikit-learn ≥ 1.4, scipy, matplotlib.

## Running (in order)
```bash
cd src
python 01_eda.py         # exploratory analysis -> out/eda.json, fig/01..05
python 02_tuning.py      # temporal cross-validation on 2023 (~6 min)
python 04_tuning_fig.py  # sensitivity chart -> fig/06
python 03_evaluate.py    # train 2023, test 2024, 5 seeds (~25 min)
python 05_figuras_teste.py  # charts 07 and 08
```
Adjust the `FIG`/`OUT` folders in `src/style.py` if needed.

## Structure
| File | Contents |
|---|---|
| `src/common.py` | loading, scope filtering, leak-free features, synthetic anomaly injection, metrics |
| `src/models.py` | models, hyperparameter grids, z-score rule |
| `src/01_eda.py` | diagnosis of missing values, outliers, disallowances, correlations |
| `src/02_tuning.py` | tuning with 3 temporal folds (expanding window) |
| `src/03_evaluate.py` | final test, default × tuned, stability, interpretation, audit queue |
| `src/04_tuning_fig.py`, `src/05_figuras_teste.py` | sensitivity and AUC/configuration charts |
| `out/` | tables (CSV/JSON) with every number in the report |
| `fig/` | charts |

`out/fila_auditoria_top1pct_2024.csv` is the prioritized queue (1% of 2024's documents) with the reason for each alert.
Alert = a statistically atypical document to be checked, not an indication of wrongdoing.
