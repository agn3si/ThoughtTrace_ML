"""Selección de features dentro de cada fold externo de la CV anidada (solo con su entrenamiento).

1. Filtro de redundancia (no supervisado): de cada par con |Spearman| > umbral se conserva
   la feature que aparece antes en el catálogo (el orden del catálogo refleja la prioridad
   de interpretabilidad dentro de cada grupo).
2. Estabilidad L1: remuestreos bootstrap por usuario del entrenamiento; se cuenta cuántas veces
   una LogReg L1 deja cada feature con coeficiente ≠ 0. Se hace para la binaria (¿insatisfecho?)
   y para la etapa 2 (¿qué tipo de queja?) y se toma la frecuencia mayor.
3. Lista final: features con frecuencia ≥ mínimo, entre `min_features` y `max_features`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import SEED
from features import CATALOGO
from modelos import X_de
from transformadores import construir_preprocesador

GRUPO = dict(zip(CATALOGO.feature, CATALOGO.grupo))
ORDEN = {f: i for i, f in enumerate(CATALOGO.feature)}


def nombre_base(columna: str) -> str:
    """Columna del preprocesador → feature del catálogo (tema_3 → tema_tarea, etc.)."""
    if columna.startswith("tema_"):
        return "tema_tarea"
    if columna.startswith("conv_prev_reaction"):
        return "conv_prev_reaction"
    return columna


def matriz(df_tr: pd.DataFrame, features: list[str], df_ap: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ajusta el preprocesador con df_tr y devuelve la matriz (de df_ap o df_tr) con nombres."""
    pre = construir_preprocesador(features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre.fit(X_de(df_tr, features), df_tr.y_bin)
        Z = pre.transform(X_de(df_tr if df_ap is None else df_ap, features))
    return pd.DataFrame(Z, columns=pre.get_feature_names_out(), index=(df_tr if df_ap is None else df_ap).index)


# ---------------------------------------------------------------------------
# 1. Redundancia
# ---------------------------------------------------------------------------
def filtro_redundancia(df_tr: pd.DataFrame, features: list[str], umbral: float = 0.85):
    Z = matriz(df_tr, features)
    # Solo features escalares (las categóricas one-hot no se comparan por Spearman)
    cols = [f for f in features if f in Z.columns and Z[f].nunique() > 1]
    R = Z[cols].corr(method="spearman")
    pares, quitar = [], set()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = R.loc[a, b]
            if abs(r) > umbral:
                conserva, elimina = (a, b) if ORDEN[a] < ORDEN[b] else (b, a)
                pares.append({"feature_a": a, "feature_b": b, "spearman": r, "conserva": conserva, "elimina": elimina})
                quitar.add(elimina)
    constantes = [f for f in features if f in Z.columns and Z[f].nunique() <= 1]
    quitar |= set(constantes)
    return [f for f in features if f not in quitar], pd.DataFrame(pares), R, constantes


# ---------------------------------------------------------------------------
# 2. Estabilidad L1 con bootstrap de usuarios
# ---------------------------------------------------------------------------
def _frecuencias_l1(Z: pd.DataFrame, y: np.ndarray, grupos: np.ndarray, n_boot: int, C: float, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    usuarios = np.unique(grupos)
    pos = {u: np.where(grupos == u)[0] for u in usuarios}
    multiclase = len(np.unique(y)) > 2
    cuenta = pd.Series(0.0, index=Z.columns)
    for _ in range(n_boot):
        elegidos = rng.choice(usuarios, len(usuarios), replace=True)
        idx = np.concatenate([pos[u] for u in elegidos])
        m = LogisticRegression(penalty="l1", C=C, solver="saga" if multiclase else "liblinear",
                               class_weight="balanced", max_iter=3000, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(Z.to_numpy()[idx], y[idx])
        activo = (np.abs(m.coef_) > 1e-8).any(axis=0)
        cuenta += activo
    return cuenta / n_boot


def elegir_final(resumen: pd.DataFrame, cand: list[str], fmin: float, nmin: int, nmax: int) -> list[str]:
    r = resumen.loc[[f for f in cand if f in resumen.index]].sort_values("freq_max", ascending=False)
    elegidas = list(r.index[r.freq_max >= fmin])
    if len(elegidas) < nmin:
        elegidas = list(r.index[:nmin])
    elegidas = elegidas[:nmax]
    return [f for f in CATALOGO.feature if f in elegidas]  # orden del catálogo


# ---------------------------------------------------------------------------
# Selección dentro de un fold externo de la CV anidada
# ---------------------------------------------------------------------------
def seleccionar(df_tr: pd.DataFrame, candidatas: list[str], cfg: dict, seed: int = SEED) -> dict:
    """Procedimiento completo con SOLO las filas de entrenamiento recibidas (el fold externo de
    prueba nunca entra aquí): redundancia → estabilidad L1 (binaria y etapa 2) → lista final."""
    tras_red, pares, _, constantes = filtro_redundancia(df_tr, candidatas, cfg["umbral_redundancia"])
    Z = matriz(df_tr, tras_red)
    fb = _frecuencias_l1(Z, df_tr.y_bin.to_numpy(), df_tr.user_id.to_numpy(), cfg["n_boot_estabilidad"],
                         cfg["C_l1"], seed)
    ins = df_tr[df_tr.y_bin == 1]
    f2 = _frecuencias_l1(Z.loc[ins.index], ins.y5.to_numpy(), ins.user_id.to_numpy(), cfg["n_boot_estabilidad"],
                         cfg["C_l1"] * 4, seed + 100)
    por_col = pd.DataFrame({"columna": Z.columns, "feature": [nombre_base(c) for c in Z.columns],
                            "freq_binaria": fb.values, "freq_etapa2": f2.values})
    r = por_col.groupby("feature")[["freq_binaria", "freq_etapa2"]].max()
    r["freq_max"] = r.max(axis=1)
    r["grupo"] = r.index.map(GRUPO)
    finales = elegir_final(r, tras_red, cfg["frecuencia_minima"], cfg["min_features"], cfg["max_features"])
    return {"finales": finales, "frecuencias": r.sort_values("freq_max", ascending=False), "pares": pares,
            "descartadas_redundancia": sorted(set(candidatas) - set(tras_red)), "constantes": constantes}
