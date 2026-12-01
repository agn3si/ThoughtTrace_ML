"""Reglas de decisión elegidas con predicciones OUT-OF-FOLD del entrenamiento.

Por qué hace falta: con 72% de aprobación y señal débil, la clase mayoritaria casi
siempre tiene el puntaje más alto, así que `argmax` predice "explicit_affirmation" casi
siempre (en la 1.ª iteración, F1 de content_relevance = 0.000). El argmax no es la regla
que maximiza el F1 macro.

- Binaria:   umbral sobre el puntaje de "insatisfecho" que maximiza el F1 macro (OOF).
- Multiclase: desplazamientos aditivos por clase, pred = argmax_k (L_k + b_k), con
              L = log-probabilidad (o puntaje de decision_function) y b_0 = 0. Los b_k se
              ajustan por ascenso coordenado para maximizar el F1 macro OOF.
- Jerárquica suave: P = [1 − p_insat, p_insat · P(k | insat)] y luego desplazamientos.

Los umbrales/desplazamientos se eligen SOLO con OOF del entrenamiento y se aplican sin
cambios al hold-out.
"""
from __future__ import annotations

import numpy as np


def es_probabilidad(S: np.ndarray) -> bool:
    S = np.asarray(S)
    return S.ndim == 2 and S.min() >= -1e-9 and S.max() <= 1 + 1e-9 and np.allclose(S.sum(axis=1), 1, atol=1e-3)


def a_log(S: np.ndarray) -> np.ndarray:
    """Log-probabilidad si S es probabilidad; si son puntajes, se dejan igual."""
    S = np.asarray(S, dtype=float)
    return np.log(np.clip(S, 1e-6, 1)) if es_probabilidad(S) else S


def _f1(y, pred, K):
    """F1 macro rápido (equivale a f1_score(average="macro", labels=range(K), zero_division=0))."""
    cm = np.bincount(np.asarray(y) * K + np.asarray(pred), minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


# ---------------------------------------------------------------------------
# Binaria
# ---------------------------------------------------------------------------
def umbral_f1_macro(y, s, n: int = 199) -> tuple[float, float]:
    """Umbral (sobre el puntaje de la clase 1) que maximiza el F1 macro. Devuelve (umbral, F1)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    cand = np.unique(np.quantile(s, np.linspace(0.005, 0.995, n)))
    f1s = [_f1(y, (s >= u).astype(int), 2) for u in cand]
    i = int(np.argmax(f1s))
    return float(cand[i]), float(f1s[i])


def puntaje_clase1(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    return S[:, 1] if S.ndim == 2 else S


# ---------------------------------------------------------------------------
# Multiclase
# ---------------------------------------------------------------------------
def predecir_desplazado(S: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.argmax(a_log(S) + np.asarray(b)[None, :], axis=1)


def ajustar_desplazamientos(y, S, n_pasadas: int = 4, n_rejilla: int = 61) -> tuple[np.ndarray, float]:
    """Ascenso coordenado sobre b_1..b_{K-1} (b_0 = 0) para maximizar el F1 macro.

    Se prueban dos puntos de partida (b = 0 y b = −log prior, la corrección "balanceada")
    y se queda el mejor. La rejilla de cada b_k abarca ±3 desviaciones de L_k.
    """
    y = np.asarray(y)
    L = a_log(S)
    K = L.shape[1]
    prior = np.bincount(y, minlength=K) / len(y)
    rango = 3 * L.std(axis=0).clip(min=1e-3)
    mejor_b, mejor_f = None, -1.0
    inicios = [np.zeros(K)]
    if es_probabilidad(S):
        b0 = -np.log(np.clip(prior, 1e-6, 1))
        inicios.append(b0 - b0[0])
    for b in inicios:
        b = b.astype(float).copy()
        f = _f1(y, np.argmax(L + b, axis=1), K)
        for _ in range(n_pasadas):
            cambio = False
            for k in range(1, K):
                rejilla = b[k] + np.linspace(-rango[k], rango[k], n_rejilla)
                for v in rejilla:
                    bb = b.copy()
                    bb[k] = v
                    fv = _f1(y, np.argmax(L + bb, axis=1), K)
                    if fv > f + 1e-9:
                        f, b, cambio = fv, bb, True
            if not cambio:
                break
        if f > mejor_f:
            mejor_f, mejor_b = f, b
    return mejor_b, float(mejor_f)


# ---------------------------------------------------------------------------
# Jerárquica
# ---------------------------------------------------------------------------
def jerarquica_suave(p_insat: np.ndarray, P_queja: np.ndarray) -> np.ndarray:
    """(n, 5): [p(aprobación), p(insat)·p(k | insat) para las 4 quejas]."""
    p = np.asarray(p_insat, dtype=float)[:, None]
    return np.column_stack([1 - p[:, 0], p * np.asarray(P_queja, dtype=float)])


# ---------------------------------------------------------------------------
# Interfaz común
# ---------------------------------------------------------------------------
class ReglaDecision:
    """Ajusta (con OOF) y aplica la regla según el número de clases."""

    def __init__(self, n_clases: int):
        self.K = n_clases

    def ajustar(self, y, S):
        if self.K == 2:
            self.umbral_, self.f1_oof_ = umbral_f1_macro(y, puntaje_clase1(S))
        else:
            self.b_, self.f1_oof_ = ajustar_desplazamientos(y, S)
        return self

    def predecir(self, S):
        if self.K == 2:
            return (puntaje_clase1(S) >= self.umbral_).astype(int)
        return predecir_desplazado(S, self.b_)

    def a_dict(self) -> dict:
        if self.K == 2:
            return {"tipo": "umbral", "umbral": self.umbral_, "f1_macro_oof": self.f1_oof_}
        return {"tipo": "desplazamientos", "b": [float(v) for v in self.b_], "f1_macro_oof": self.f1_oof_}


def predecir_argmax(S) -> np.ndarray:
    S = np.asarray(S)
    if S.ndim == 1:
        return (S >= 0).astype(int)
    return S.argmax(axis=1)
