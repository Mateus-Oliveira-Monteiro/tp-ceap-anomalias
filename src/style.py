"""Estilo único dos gráficos (paleta categórica de referência, ordem fixa)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SEQ = "#2a78d6"
# cor segue a entidade (modelo), nunca a posição no ranking
MODEL_COLORS = {
    "Isolation Forest": "#2a78d6",
    "LOF": "#eb6834",
    "One-Class SVM": "#1baf7a",
    "Ensemble": "#6250d6",
    "Regra z-score": "#8a8984",
    "Aleatório": "#c3c2b7",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "font.size": 10, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})

FIG = "/home/claude/tp/fig"
OUT = "/home/claude/tp/out"
