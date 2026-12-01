"""Catálogo fijo de 12 modelos (estimador + rejilla de hiperparámetros), pipelines y CV agrupada por usuario.

Todo el preprocesamiento vive dentro del Pipeline (o de `CacheFolds`) y se ajusta en cada fold. Los
folds vienen de una columna agrupada por usuario: ningún usuario aparece a la vez en entrenamiento y
validación.
"""
from __future__ import annotations

import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from config import N_JOBS, SEED
from evaluacion import ap_bin, ap_macro
from transformadores import columnas_entrada, construir_preprocesador

CW = [None, "balanced"]


def _catalogo():
    """Lista FIJA de 12 modelos, definida a priori para cubrir familias distintas (incluye los
    modelos vistos en el curso). Todos pasan a la búsqueda de hiperparámetros."""
    from lightgbm import LGBMClassifier
    from sklearn import discriminant_analysis as da, ensemble as en, linear_model as lm, naive_bayes as nb
    from sklearn import neighbors as ne, neural_network as nn, svm, tree
    from xgboost import XGBClassifier

    # nombre: (constructor, rejilla, rango_de_simplicidad, n_iter, familia)
    # rango: 1 lineal · 2 probabilístico/instancias · 3 árbol · 4 ensamble · 5 boosting · 6 kernel/red
    return {
        "LogisticRegression": (lambda: lm.LogisticRegression(max_iter=3000, random_state=SEED),
                               {"C": loguniform(1e-3, 30), "class_weight": CW}, 1, 6, "lineal"),
        "RidgeClassifier": (lambda: lm.RidgeClassifier(random_state=SEED),
                            {"alpha": loguniform(1e-2, 1e3), "class_weight": CW}, 1, 6, "lineal"),
        "LinearSVC": (lambda: svm.LinearSVC(max_iter=20000, random_state=SEED),
                      {"C": loguniform(1e-3, 3), "class_weight": CW}, 1, 6, "lineal"),
        "LinearDiscriminantAnalysis": (lambda: da.LinearDiscriminantAnalysis(solver="lsqr"),
                                       {"shrinkage": [None, "auto", 0.05, 0.1, 0.3, 0.6]}, 1, 6, "lineal"),
        "GaussianNB": (lambda: nb.GaussianNB(), {"var_smoothing": loguniform(1e-10, 1e-1)}, 2, 6, "probabilístico"),
        "KNeighborsClassifier": (lambda: ne.KNeighborsClassifier(),
                                 {"n_neighbors": randint(5, 150), "weights": ["uniform", "distance"]}, 2, 6,
                                 "instancias"),
        "DecisionTreeClassifier": (lambda: tree.DecisionTreeClassifier(random_state=SEED),
                                   {"max_depth": randint(2, 12), "min_samples_leaf": randint(10, 150),
                                    "class_weight": CW}, 3, 6, "árbol"),
        "RandomForestClassifier": (lambda: en.RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=SEED),
                                   {"max_depth": [4, 6, 8, 12, 16, None], "min_samples_leaf": randint(5, 60),
                                    "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced_subsample"]},
                                   4, 6, "ensamble de árboles"),
        "LGBMClassifier": (lambda: LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1),
                           {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.01, 0.1),
                            "num_leaves": [7, 15, 31], "min_child_samples": randint(20, 120),
                            "colsample_bytree": uniform(0.5, 0.5), "subsample": uniform(0.6, 0.4),
                            "reg_lambda": loguniform(1e-2, 10), "class_weight": CW}, 5, 6, "boosting"),
        "XGBClassifier": (lambda: XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0),
                          {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.01, 0.1),
                           "max_depth": randint(2, 7), "min_child_weight": loguniform(1, 20),
                           "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                           "reg_lambda": loguniform(1e-1, 20)}, 5, 6, "boosting"),
        "SVC": (lambda: svm.SVC(kernel="rbf", random_state=SEED),
                {"C": loguniform(0.05, 10), "gamma": ["scale", 0.003, 0.01, 0.03, 0.1], "class_weight": CW}, 6, 6,
                "kernel"),
        "MLPClassifier": (lambda: nn.MLPClassifier(early_stopping=True, max_iter=400, random_state=SEED),
                          {"hidden_layer_sizes": [(32,), (64,), (64, 32)], "alpha": loguniform(1e-4, 1),
                           "learning_rate_init": loguniform(3e-4, 3e-3)}, 6, 6, "red neuronal"),
    }


CATALOGO_MODELOS = _catalogo()
SIMPLICIDAD = {k: v[2] for k, v in CATALOGO_MODELOS.items()}
FAMILIA = {k: v[4] for k, v in CATALOGO_MODELOS.items()}
MODELOS = list(CATALOGO_MODELOS)


def estimador(nombre: str, params: dict | None = None):
    est = CATALOGO_MODELOS[nombre][0]()
    if params:
        est.set_params(**params)
    return est


def pipeline(features: list[str], nombre: str, params: dict | None = None) -> Pipeline:
    """Preprocesador (se ajusta con las filas que reciba `fit`) → modelo."""
    return Pipeline([("pre", construir_preprocesador(features)), ("modelo", estimador(nombre, params))])


def X_de(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df[columnas_entrada(features)]


# ---------------------------------------------------------------------------
# Puntajes y métrica principal
# ---------------------------------------------------------------------------
def puntajes(modelo, X) -> np.ndarray:
    """Probabilidades si el modelo las da; si no, decision_function. Siempre (n, K)."""
    try:
        S = modelo.predict_proba(X)
    except (AttributeError, NotImplementedError):
        S = modelo.decision_function(X)
    S = np.asarray(S, dtype=float)
    if S.ndim == 1:
        S = np.column_stack([-S, S])
    return S


def splits_desde_fold(fold) -> list[tuple[np.ndarray, np.ndarray]]:
    fold = np.asarray(fold)
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in sorted(np.unique(fold)) if k >= 0]


# ---------------------------------------------------------------------------
# OOF y ajuste final
# ---------------------------------------------------------------------------


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _fit_fold(est, X, y, tr, va):
    m = clone(est)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X.iloc[tr], y[tr])
    return va, puntajes(m, X.iloc[va]), time.time() - t0


def oof(est, X: pd.DataFrame, y, fold, n_clases: int, n_jobs: int = N_JOBS, filas_ajuste=None) -> tuple[np.ndarray, float]:
    """Puntajes out-of-fold. `filas_ajuste` (bool): solo esas filas del fold de entrenamiento
    se usan para ajustar (p. ej. etapa 2 = solo insatisfechas), pero se predicen TODAS las
    filas del fold de validación."""
    y = np.asarray(y)
    sp = splits_desde_fold(fold)
    if filas_ajuste is not None:
        filas_ajuste = np.asarray(filas_ajuste)
        sp = [(tr[filas_ajuste[tr]], va) for tr, va in sp]
    t0 = time.time()
    res = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_fit_fold)(est, X, y, tr, va) for tr, va in sp)
    S = np.full((len(y), n_clases), np.nan)
    for va, s, _ in res:
        S[va] = s
    return S, time.time() - t0


def ajustar(est, X, y):
    m = clone(est)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, np.asarray(y))
    return m, time.time() - t0


# ---------------------------------------------------------------------------
# Versión rápida y equivalente: el preprocesador (que no depende del modelo ni de sus
# hiperparámetros) se ajusta UNA vez por fold con las filas de entrenamiento de ese fold, y
# todas las combinaciones modelo × hiperparámetros reutilizan las matrices transformadas.
# Mismo resultado que un Pipeline dentro de la CV, sin reajustar el preprocesamiento cientos
# de veces. Nunca se ajusta nada con filas de validación.
# ---------------------------------------------------------------------------
def _preprocesar(features, X, tr, va):
    from transformadores import construir_preprocesador
    pre = construir_preprocesador(features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Ztr = pre.fit_transform(X.iloc[tr])
        Zva = pre.transform(X.iloc[va]) if len(va) else None
    return pre, np.asarray(Ztr, dtype=np.float64), None if Zva is None else np.asarray(Zva, dtype=np.float64)


class CacheFolds:
    """Matrices preprocesadas por fold interno (ajustadas solo con el entrenamiento del fold)."""

    def __init__(self, features: list[str], X: pd.DataFrame, fold, n_jobs: int = N_JOBS):
        self.features, self.X = features, X
        self.splits = splits_desde_fold(fold)
        t0 = time.time()
        res = joblib.Parallel(n_jobs=n_jobs)(
            joblib.delayed(_preprocesar)(features, X, tr, va) for tr, va in self.splits)
        self.Z = [(Ztr, Zva) for _, Ztr, Zva in res]
        self.t_pre = time.time() - t0

    def completo(self):
        """Preprocesador ajustado con TODAS las filas de entrenamiento (para el ajuste final)."""
        if not hasattr(self, "_pre_full"):
            idx = np.arange(len(self.X))
            self._pre_full, self._Z_full, _ = _preprocesar(self.features, self.X, idx, idx[:0])
        return self._pre_full, self._Z_full


def _fit_score(nombre, params, Ztr, ytr, Zva):
    est = estimador(nombre, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(Ztr, ytr)
    return puntajes(est, Zva)


def buscar_rapido(nombre: str, cache: CacheFolds, y, n_iter: int | None = None, n_jobs: int = N_JOBS) -> dict:
    """Búsqueda aleatoria (rejilla del catálogo, semilla 42) puntuada con PR-AUC sobre las matrices en caché."""
    from sklearn.model_selection import ParameterSampler
    _, rejilla, _, n_def, _ = CATALOGO_MODELOS[nombre]
    n_iter = n_iter or n_def
    y = np.asarray(y)
    t0 = time.time()
    cand = [{k: _py(v) for k, v in p.items()} for p in ParameterSampler(rejilla, n_iter, random_state=SEED)]
    tareas = [(i, j) for i in range(len(cand)) for j in range(len(cache.splits))]
    res = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_puntuar)(nombre, cand[i], cache.Z[j][0], y[cache.splits[j][0]], cache.Z[j][1], y[cache.splits[j][1]])
        for i, j in tareas)
    punt = np.full((len(cand), len(cache.splits)), np.nan)
    for (i, j), v in zip(tareas, res):
        punt[i, j] = v
    media = np.nanmean(np.where(np.isnan(punt).any(axis=1, keepdims=True), np.nan, punt), axis=1)
    if np.all(np.isnan(media)):
        raise RuntimeError(f"{nombre}: todas las combinaciones fallaron")
    b = int(np.nanargmax(media))
    tabla = pd.DataFrame({"params": [str(c) for c in cand], "pr_auc_media": media, "pr_auc_sd": punt.std(axis=1)})
    return {"modelo": nombre, "params": cand[b], "pr_auc_busqueda": float(media[b]), "pr_auc_busqueda_sd": float(punt[b].std()),
            "n_iter": n_iter, "n_fallidas": int(np.isnan(media).sum()), "t_busqueda_s": time.time() - t0, "tabla": tabla}


def _puntuar(nombre, params, Ztr, ytr, Zva, yva):
    try:
        S = _fit_score(nombre, params, Ztr, ytr, Zva)
    except Exception:  # noqa: BLE001  (combinación inválida → NaN, como error_score=np.nan)
        return np.nan
    return ap_bin(yva, S) if S.shape[1] == 2 else ap_macro(yva, S)


def oof_rapido(nombre: str, params: dict, cache: CacheFolds, y, n_clases: int, n_jobs: int = N_JOBS):
    y = np.asarray(y)
    t0 = time.time()
    res = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_fit_score)(nombre, params, cache.Z[j][0], y[cache.splits[j][0]], cache.Z[j][1])
        for j in range(len(cache.splits)))
    S = np.full((len(y), n_clases), np.nan)
    for j, s in enumerate(res):
        S[cache.splits[j][1]] = s
    return S, time.time() - t0
