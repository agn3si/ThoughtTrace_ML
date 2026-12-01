"""Métricas, intervalos bootstrap por usuario y regla de elección entre alternativas.

Copiado de `proyectoML-main/src/evaluation.py` (1.ª iteración) con funciones añadidas al final.

Reglas implementadas (encargo §5):
- Métrica principal sin umbral: binaria → PR-AUC (average precision) de la clase
  positiva (*insatisfecho*); multiclase → PR-AUC macro uno-contra-resto.
- IC 95% por bootstrap de **usuarios** (se remuestrean usuarios con reemplazo; cada
  fila hereda el peso de su usuario). Las comparaciones usan bootstrap **pareado**
  (mismos remuestreos para las dos alternativas) y reportan el IC de la diferencia.
- "Promediada por usuario" = cada fila pesa 1/n_usuario.
- Elección: gana la mejor en CV; si la diferencia con una alternativa más simple
  cabe en el IC (el IC de la diferencia incluye 0), gana la más simple.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score

from config import N_BOOT, SEED

Metrica = Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]


# ---------------------------------------------------------------------------
# Métricas base (aceptan pesos por fila)
# ---------------------------------------------------------------------------
def ap_bin(y, s, w=None) -> float:
    """PR-AUC (average precision) de la clase 1; `s` = puntaje o probabilidad de la clase 1."""
    s = s[:, 1] if s.ndim == 2 else s
    if len(np.unique(y)) < 2:
        return np.nan
    return average_precision_score(y, s, sample_weight=w)


def roc_bin(y, s, w=None) -> float:
    s = s[:, 1] if s.ndim == 2 else s
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s, sample_weight=w)


def ap_macro(y, S, w=None, clases=None) -> float:
    """PR-AUC macro uno-contra-resto; `y` con índices 0..K-1 y `S` de forma (n, K)."""
    vals = []
    for k in range(S.shape[1]):
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            vals.append(average_precision_score(yk, S[:, k], sample_weight=w))
    return float(np.mean(vals)) if vals else np.nan


def roc_macro(y, S, w=None) -> float:
    vals = []
    for k in range(S.shape[1]):
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            vals.append(roc_auc_score(yk, S[:, k], sample_weight=w))
    return float(np.mean(vals)) if vals else np.nan


def ap_por_clase(y, S, w=None) -> np.ndarray:
    return np.array([average_precision_score((y == k).astype(int), S[:, k], sample_weight=w)
                     if 0 < (y == k).sum() < len(y) else np.nan for k in range(S.shape[1])])


def pesos_usuario(grupos) -> np.ndarray:
    g = pd.Series(np.asarray(grupos))
    return (1.0 / g.map(g.value_counts())).to_numpy()


# ---------------------------------------------------------------------------
# Bootstrap por usuario
# ---------------------------------------------------------------------------
def _pesos_bootstrap(grupos, B: int, seed: int):
    """Genera B vectores de pesos por fila: nº de veces que se eligió a su usuario."""
    codigos, uniq = pd.factorize(pd.Series(np.asarray(grupos)))
    rng = np.random.default_rng(seed)
    n_u = len(uniq)
    for _ in range(B):
        cuenta = np.bincount(rng.integers(0, n_u, n_u), minlength=n_u)
        yield cuenta[codigos].astype(float)


def _matriz_pesos(grupos, B: int, seed: int) -> np.ndarray:
    return np.stack(list(_pesos_bootstrap(grupos, B, seed)))


# Versiones vectorizadas (B remuestreos a la vez) de AP y ROC-AUC con pesos.
# Equivalen a average_precision_score / roc_auc_score de scikit-learn con sample_weight.
def _ap_lote(y, s, W) -> np.ndarray:
    orden = np.argsort(-s, kind="mergesort")
    s_o, y_o, W_o = s[orden], y[orden].astype(float), W[:, orden]
    corte = np.r_[np.where(np.diff(s_o))[0], len(s_o) - 1]
    tp = np.cumsum(W_o * y_o, axis=1)[:, corte]
    fp = np.cumsum(W_o * (1 - y_o), axis=1)[:, corte]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = tp / tp[:, -1:]
        rec_ant = np.concatenate([np.zeros((W.shape[0], 1)), rec[:, :-1]], axis=1)
        ap = np.sum((rec - rec_ant) * prec, axis=1)
    ap[(tp[:, -1] == 0) | (fp[:, -1] == 0)] = np.nan
    return ap


def _roc_lote(y, s, W) -> np.ndarray:
    orden = np.argsort(-s, kind="mergesort")
    s_o, y_o, W_o = s[orden], y[orden].astype(float), W[:, orden]
    corte = np.r_[np.where(np.diff(s_o))[0], len(s_o) - 1]
    tp = np.cumsum(W_o * y_o, axis=1)[:, corte]
    fp = np.cumsum(W_o * (1 - y_o), axis=1)[:, corte]
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = np.concatenate([np.zeros((W.shape[0], 1)), tp / tp[:, -1:]], axis=1)
        fpr = np.concatenate([np.zeros((W.shape[0], 1)), fp / fp[:, -1:]], axis=1)
        auc = np.trapezoid(tpr, fpr, axis=1)
    auc[(tp[:, -1] == 0) | (fp[:, -1] == 0)] = np.nan
    return auc


def _lote(fn, y, s, W) -> np.ndarray | None:
    """Evalúa `fn` para cada fila de pesos de W; None si no hay versión vectorizada."""
    if fn is ap_bin or fn is roc_bin:
        s1 = s[:, 1] if s.ndim == 2 else s
        return (_ap_lote if fn is ap_bin else _roc_lote)(np.asarray(y), s1, W)
    if fn is ap_macro or fn is roc_macro:
        f = _ap_lote if fn is ap_macro else _roc_lote
        cols = [f((y == k).astype(int), s[:, k], W) for k in range(s.shape[1]) if 0 < (y == k).sum() < len(y)]
        return np.nanmean(np.stack(cols, axis=1), axis=1)
    return None


def _valores_lote(fn, y, s, W) -> np.ndarray:
    v = _lote(fn, y, s, W)
    if v is not None:
        return v
    out = []
    for w in W:
        m = w > 0
        out.append(fn(y[m], s[m], w[m]))
    return np.asarray(out, dtype=float)


def bootstrap(fn: Metrica, y, s, grupos, B: int = N_BOOT, seed: int = SEED, por_usuario: bool = False) -> dict:
    """Estimación puntual e IC 95% por bootstrap de usuarios.

    `por_usuario=True`: cada fila pesa además 1/n_usuario (métrica promediada por usuario).
    """
    y, s = np.asarray(y), np.asarray(s)
    base_w = pesos_usuario(grupos) if por_usuario else np.ones(len(y))
    punto = fn(y, s, base_w if por_usuario else None)
    W = _matriz_pesos(grupos, B, seed) * base_w
    lo, hi = np.nanpercentile(_valores_lote(fn, y, s, W), [2.5, 97.5])
    return {"valor": punto, "ic_inf": lo, "ic_sup": hi}


def bootstrap_diferencia(fn: Metrica, y, s_a, s_b, grupos, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Diferencia (A − B) con IC 95% por bootstrap **pareado** de usuarios."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a), np.asarray(s_b)
    punto = fn(y, s_a, None) - fn(y, s_b, None)
    W = _matriz_pesos(grupos, B, seed)
    vals = _valores_lote(fn, y, s_a, W) - _valores_lote(fn, y, s_b, W)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"dif": punto, "ic_inf": lo, "ic_sup": hi}


# ---------------------------------------------------------------------------
# Añadido en la 2.ª iteración: F1 macro sobre predicciones (para bootstrap)
# ---------------------------------------------------------------------------
def f1_macro_pred(y, pred, w=None, n_clases: int | None = None) -> float:
    """F1 macro sobre etiquetas predichas (índices 0..K-1). `pred` va en el lugar de `s`."""
    k = n_clases if n_clases is not None else int(max(np.max(y), np.max(pred)) + 1)
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    # Versión rápida con pesos (equivale a f1_score(average="macro", labels=range(k), zero_division=0))
    cm = np.bincount(y * k + pred, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)))


def metrica_f1(n_clases: int) -> Metrica:
    def f(y, pred, w=None):
        return f1_macro_pred(y, pred, w, n_clases)
    return f


def metricas_completas(y, S, pred, grupos, clases: list[str], B: int = N_BOOT) -> dict:
    """PR-AUC (binaria: de 'insatisfecho'; multiclase: macro OvR), F1 macro, F1 y recall por clase,
    con IC 95% por bootstrap de usuarios."""
    y, S, pred = np.asarray(y), np.asarray(S), np.asarray(pred)
    K = len(clases)
    fn_ap = ap_bin if K == 2 else ap_macro
    pr = bootstrap(fn_ap, y, S, grupos, B)
    f1 = bootstrap(metrica_f1(K), y, pred, grupos, B)
    out = {"pr_auc": pr["valor"], "pr_auc_inf": pr["ic_inf"], "pr_auc_sup": pr["ic_sup"],
           "f1_macro": f1["valor"], "f1_macro_inf": f1["ic_inf"], "f1_macro_sup": f1["ic_sup"],
           "recall_macro": recall_score(y, pred, average="macro", labels=range(K), zero_division=0),
           "exactitud": accuracy_score(y, pred)}
    f1c = f1_score(y, pred, average=None, labels=range(K), zero_division=0)
    recc = recall_score(y, pred, average=None, labels=range(K), zero_division=0)
    for c, a, b in zip(clases, f1c, recc):
        out[f"f1_{c}"] = a
        out[f"recall_{c}"] = b
    if K > 2:
        for c, v in zip(clases, ap_por_clase(y, S)):
            out[f"pr_auc_{c}"] = v
    return out
