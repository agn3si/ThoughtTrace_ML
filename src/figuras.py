"""Estilo y figuras comunes (paleta categórica validada, orden fijo; secuencial de un solo tono)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR
from datos import CORTO, REACTION_LABELS

# Paleta categórica de referencia (orden fijo; la clase siempre conserva su color)
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR_CLASE = dict(zip(REACTION_LABELS, PALETA[:5]))
COLOR_BIN = {"satisfecho": PALETA[0], "insatisfecho": PALETA[1]}
TEXTO, TEXTO_2, GRID = "#191919", "#666666", "#e6e5e0"


def estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b8b7b0", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.labelcolor": TEXTO, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "text.color": TEXTO,
        "legend.frameon": False, "font.size": 9.5, "lines.linewidth": 2,
    })


def guardar(fig, nombre: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{nombre}.png", bbox_inches="tight")


def matriz_confusion(ax, y, pred, clases: list[str], titulo: str = ""):
    """Matriz normalizada por fila (recall), en %, con escala secuencial de un solo tono."""
    from sklearn.metrics import confusion_matrix

    K = len(clases)
    M = confusion_matrix(y, pred, labels=range(K), normalize="true") * 100
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
    nombres = [CORTO.get(c, c) for c in clases]
    ax.set_xticks(range(K), nombres, rotation=30, ha="right")
    ax.set_yticks(range(K), nombres)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.grid(False)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 55 else TEXTO)
    ax.set_title(titulo)
    return M


def barras_ic(ax, etiquetas, valores, inf, sup, color=PALETA[0], horizontal=True, ref=None):
    """Barras finas con IC 95% (bigotes) y línea de referencia opcional."""
    pos = np.arange(len(valores))
    err = np.vstack([np.asarray(valores) - np.asarray(inf), np.asarray(sup) - np.asarray(valores)])
    if horizontal:
        ax.barh(pos, valores, height=0.6, color=color, xerr=err, error_kw={"ecolor": TEXTO_2, "lw": 1, "capsize": 2})
        ax.set_yticks(pos, etiquetas)
        ax.invert_yaxis()
        if ref is not None:
            ax.axvline(ref, color=TEXTO_2, lw=1, ls="--")
    else:
        ax.bar(pos, valores, width=0.6, color=color, yerr=err, error_kw={"ecolor": TEXTO_2, "lw": 1, "capsize": 2})
        ax.set_xticks(pos, etiquetas, rotation=30, ha="right")
        if ref is not None:
            ax.axhline(ref, color=TEXTO_2, lw=1, ls="--")


def composicion_apilada(ax, tabla: pd.DataFrame, clases=REACTION_LABELS):
    """Barras apiladas horizontales: proporción de cada clase por categoría (filas de `tabla`)."""
    izq = np.zeros(len(tabla))
    for c in clases:
        v = tabla[c].to_numpy()
        ax.barh(range(len(tabla)), v, left=izq, color=COLOR_CLASE[c], height=0.65, label=CORTO[c],
                edgecolor="white", linewidth=1)
        izq += v
    ax.set_yticks(range(len(tabla)), [str(i) for i in tabla.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
