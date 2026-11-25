# TP – Detecção de anomalias nos gastos da Cota Parlamentar (CEAP)

Tarefa: detecção de anomalias não supervisionada para priorizar a auditoria de despesas.
Modelos comparados: Isolation Forest, Local Outlier Factor e One-Class SVM
(com regra z-score e ensemble como referências).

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
