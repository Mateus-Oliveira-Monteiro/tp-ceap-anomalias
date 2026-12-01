# 🏛️ Detecção de anomalias nos gastos da Cota Parlamentar (CEAP)

Detecção de anomalias **não supervisionada** sobre **todos os documentos de despesa da Cota Parlamentar de 2023 e 2024** (dados abertos da Câmara dos Deputados). O objetivo é **priorizar a auditoria**: gerar uma fila com o 1% de documentos mais atípicos, cada um com o motivo do alerta.

Modelos comparados: **Isolation Forest**, **Local Outlier Factor** e **One-Class SVM**. A regra z-score e um ensemble servem de referência.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Dados abertos](https://img.shields.io/badge/dados-C%C3%A2mara%20dos%20Deputados-2e7d32)

> ⚠️ Um alerta indica um documento **estatisticamente atípico** que merece verificação. Ele **não** indica irregularidade.

## Resultados (teste em 2024, média de 5 sementes)

| Modelo | AUC (anomalias sintéticas) | Recall no top 1% | Lift de glosas no top 1% |
|---|:---:|:---:|:---:|
| **Isolation Forest** (ajustado) | 0,896 | **30,0%** | **2,60×** |
| One-Class SVM (ajustado) | 0,910 | 25,7% | 2,53× |
| LOF (ajustado) | 0,890 | 19,1% | 0,62× |
| Ensemble | **0,940** | 29,7% | 1,97× |
| Aleatório (referência) | 0,494 | 0,9% | 0,99× |

**Impacto prático do melhor modelo (Isolation Forest):** dos **174.669** documentos de 2024 (R$ 215,2 mi), a fila de auditoria com **1.746 documentos (1%)** concentra **R$ 13,4 mi** e **14,5% de todo o valor glosado** pela Câmara.

<p align="center">
  <img src="fig/07_auc_teste.png" width="48%" alt="AUC no teste">
  <img src="fig/10_curva_captura.png" width="48%" alt="Curva de captura de glosas">
</p>
<p align="center">
  <img src="fig/12_importancia.png" width="60%" alt="Importância dos atributos por permutação">
</p>

## Metodologia

```mermaid
flowchart LR
    A[(CEAP 2023 e 2024<br/>dadosabertos.camara.leg.br)] --> B[01_eda<br/>ausentes · outliers · glosas]
    B --> C[Atributos sem vazamento<br/>common.py]
    C --> D[Injeção de anomalias<br/>sintéticas rotuladas]
    D --> E[02_tuning<br/>3 folds temporais em 2023<br/>janela expansiva]
    E --> F[03_evaluate<br/>treino 2023 → teste 2024<br/>5 sementes]
    F --> G[Padrão × ajustado<br/>estabilidade · importância]
    G --> H[[Fila de auditoria<br/>top 1% + motivo]]
```

- **Duas formas de avaliação:** anomalias **sintéticas** injetadas (com rótulo, permitem AUC e recall) e **glosas reais** da Câmara (proxy de problemas, mede lift).
- **Validação temporal:** ajuste só em 2023 e teste em 2024, sem olhar o futuro.
- **Estabilidade:** concordância entre sementes e entre modelos (Jaccard e Spearman), em `fig/11_jaccard_top1.png`.

## Dados
Baixe e descompacte em uma pasta (padrão: `/mnt/user-data/uploads`, ajuste `DATA_DIR` em `src/common.py`):
- https://www.camara.leg.br/cotas/Ano-2023.csv.zip
- https://www.camara.leg.br/cotas/Ano-2024.csv.zip

Fonte: https://dadosabertos.camara.leg.br/ (Cota Parlamentar).

## Requisitos
Python ≥ 3.10, pandas, numpy, scikit-learn ≥ 1.4, scipy, matplotlib.

## Execução (ordem)
```bash
cd src
python 01_eda.py         # análise exploratória -> out/eda.json, fig/01..05
python 02_tuning.py      # validação cruzada temporal em 2023 (~6 min)
python 04_tuning_fig.py  # gráfico de sensibilidade -> fig/06
python 03_evaluate.py    # treino 2023, teste 2024, 5 sementes (~25 min)
python 05_figuras_teste.py  # gráficos 07 e 08
```
Ajuste as pastas `FIG`/`OUT` em `src/style.py` se necessário.

## Estrutura
| Arquivo | Conteúdo |
|---|---|
| `src/common.py` | carga, recorte de escopo, atributos (sem vazamento), injeção de anomalias sintéticas, métricas |
| `src/models.py` | modelos, grades de hiperparâmetros, regra z-score |
| `src/01_eda.py` | diagnóstico de ausentes, outliers, glosas, correlações |
| `src/02_tuning.py` | ajuste com 3 folds temporais (janela expansiva) |
| `src/03_evaluate.py` | teste final, padrão × ajustado, estabilidade, interpretação, fila de auditoria |
| `src/04_tuning_fig.py`, `src/05_figuras_teste.py` | gráficos de sensibilidade e de AUC/configurações |
| `out/` | tabelas (CSV/JSON) com todos os números do relatório |
| `fig/` | gráficos |

`out/fila_auditoria_top1pct_2024.csv` é a fila priorizada (1% dos documentos de 2024) com o motivo de cada alerta.
Alerta = documento estatisticamente atípico para verificação, não indicação de irregularidade.
