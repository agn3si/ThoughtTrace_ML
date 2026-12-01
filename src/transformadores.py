"""Transformadores de scikit-learn para las features que dependen de estadísticas del
conjunto de entrenamiento. Viven dentro del Pipeline, así que se ajustan SOLO con el fold
de entrenamiento y después se aplican al fold de validación (o al hold-out):

- HistorialSuavizado: tasas previas suavizadas hacia el prior del fold de entrenamiento.
- LargoVsModelo:      z-score de la longitud respecto a la media de ese LLM.
- TasaInsatModelo:    codificación por objetivo del LLM con cross-fitting agrupado por usuario.
- TemaTarea:          KMeans sobre el embedding del primer mensaje (one-hot del cluster).

`construir_preprocesador(features)` arma el ColumnTransformer a partir de una lista de
nombres del catálogo (`features.CATALOGO`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import SEED
from datos import NEGATIVE_REACTIONS
from features import CATALOGO, EMB_TEMA, HIST_CRUDAS


class HistorialSuavizado(BaseEstimator, TransformerMixin):
    """(eventos + α·p0) / (k + α). Con k = 0 la salida es p0 (valor neutral), no 0.

    Los priors p0 se estiman en `fit` con los conteos previos de las filas de
    entrenamiento (no usan `y`, así funciona igual en binaria, 5 clases y etapa 2).
    """
    SALIDAS = ["u_tasa_neg_suav"] + [f"u_prop_{c}_suav" for c in NEGATIVE_REACTIONS] + ["conv_tasa_neg_suav"]

    def __init__(self, alpha: float = 3.0, salidas: tuple = tuple(SALIDAS)):
        self.alpha = alpha
        self.salidas = salidas

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=HIST_CRUDAS)
        k = max(X.h_u_k.sum(), 1)
        self.p0_ = {"u_tasa_neg_suav": X.h_u_neg.sum() / k,
                    "conv_tasa_neg_suav": X.h_conv_neg.sum() / max(X.h_conv_k.sum(), 1)}
        for c in NEGATIVE_REACTIONS:
            self.p0_[f"u_prop_{c}_suav"] = X[f"h_u_cnt_{c}"].sum() / k
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=HIST_CRUDAS)
        a = self.alpha
        num_den = {"u_tasa_neg_suav": (X.h_u_neg, X.h_u_k), "conv_tasa_neg_suav": (X.h_conv_neg, X.h_conv_k)}
        for c in NEGATIVE_REACTIONS:
            num_den[f"u_prop_{c}_suav"] = (X[f"h_u_cnt_{c}"], X.h_u_k)
        out = [((n + a * self.p0_[s]) / (d + a)).to_numpy() for s, (n, d) in
               ((s, num_den[s]) for s in self.salidas)]
        return np.column_stack(out)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.salidas, dtype=object)


IX_ENTRADAS = HIST_CRUDAS + ["resp_log_palabras", "resp_dens_markdown", "user_n_restricciones"]


class Interacciones(BaseEstimator, TransformerMixin):
    """Interacciones CENTRADAS historial × respuesta: z(a) · z(b).

    `a` = proporción previa suavizada de una queja (priors del fold, igual que `HistorialSuavizado`);
    `b` = rasgo de la respuesta o de la petición. Media y desviación de cada factor se calculan con
    el fold de entrenamiento. Centrar evita que el producto quede ordenado casi igual que su efecto
    principal (sin centrar, Spearman > 0.85 con la proporción y el filtro de redundancia lo elimina).
    """
    SALIDAS = ["ix_alcance_x_largo", "ix_estilo_x_markdown", "ix_contenido_x_restricciones"]
    _PARES = {"ix_alcance_x_largo": ("u_prop_scope_fit_suav", "resp_log_palabras"),
              "ix_estilo_x_markdown": ("u_prop_presentation_style_suav", "md_log"),
              "ix_contenido_x_restricciones": ("u_prop_content_relevance_suav", "user_n_restricciones")}

    def __init__(self, alpha: float = 3.0, salidas: tuple = tuple(SALIDAS)):
        self.alpha = alpha
        self.salidas = salidas

    def _factores(self, X):
        X = pd.DataFrame(X, columns=IX_ENTRADAS)
        H = pd.DataFrame(self.hist_.transform(X[HIST_CRUDAS]), columns=self.hist_.salidas, index=X.index)
        H["resp_log_palabras"] = X.resp_log_palabras.astype(float)
        H["md_log"] = np.log1p(X.resp_dens_markdown.astype(float))
        H["user_n_restricciones"] = X.user_n_restricciones.astype(float)
        return H

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=IX_ENTRADAS)
        self.hist_ = HistorialSuavizado(self.alpha).fit(X[HIST_CRUDAS])
        F = self._factores(X)
        self.media_ = F.mean()
        self.de_ = F.std().replace(0, 1.0)
        return self

    def transform(self, X):
        F = self._factores(X)
        Z = (F - self.media_) / self.de_
        return np.column_stack([(Z[a] * Z[b]).to_numpy(dtype=float) for a, b in (self._PARES[s] for s in self.salidas)])

    def get_feature_names_out(self, input_features=None):
        return np.array(self.salidas, dtype=object)


class LargoVsModelo(BaseEstimator, TransformerMixin):
    """z-score de resp_log_palabras dentro de cada LLM (media y desv. del fold de entrenamiento)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=["model_name", "resp_log_palabras"])
        self.glob_ = (X.resp_log_palabras.mean(), X.resp_log_palabras.std())
        self.stats_ = X.groupby("model_name").resp_log_palabras.agg(["mean", "std"])
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=["model_name", "resp_log_palabras"])
        m = X.model_name.map(self.stats_["mean"]).fillna(self.glob_[0])
        s = X.model_name.map(self.stats_["std"]).fillna(self.glob_[1]).clip(lower=1e-3)
        return ((X.resp_log_palabras - m) / s).to_numpy()[:, None]

    def get_feature_names_out(self, input_features=None):
        return np.array(["resp_largo_vs_modelo"], dtype=object)


class TasaInsatModelo(BaseEstimator, TransformerMixin):
    """Tasa de insatisfacción del LLM, suavizada: (neg + m·p0)/(n + m).

    Entradas: [model_name, user_id, y_bin]. `y_bin` SOLO se lee en `fit`/`fit_transform`
    (filas de entrenamiento). En `fit_transform` cada fila recibe la tasa calculada SIN su
    propio usuario (cross-fitting con GroupKFold por usuario), para que el modelo no vea su
    propia etiqueta a través de esta columna. `transform` (validación / hold-out) usa la
    tasa de todo el fold de entrenamiento y no mira `y_bin`.
    """

    def __init__(self, m: float = 20.0, n_splits: int = 5):
        self.m = m
        self.n_splits = n_splits

    def _tasas(self, X):
        p0 = X.y_bin.mean()
        g = X.groupby("model_name").y_bin.agg(["sum", "count"])
        return (g["sum"] + self.m * p0) / (g["count"] + self.m), p0

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=["model_name", "user_id", "y_bin"]).astype({"y_bin": float})
        self.tasas_, self.p0_ = self._tasas(X)
        return self

    def fit_transform(self, X, y=None, **kw):
        X = pd.DataFrame(X, columns=["model_name", "user_id", "y_bin"]).astype({"y_bin": float})
        self.fit(X)
        out = np.empty(len(X))
        n = min(self.n_splits, X.user_id.nunique())
        for tr, va in GroupKFold(n_splits=n).split(X, groups=X.user_id):
            tasas, p0 = self._tasas(X.iloc[tr])
            out[va] = X.model_name.iloc[va].map(tasas).fillna(p0).to_numpy()
        return out[:, None]

    def transform(self, X):
        X = pd.DataFrame(X, columns=["model_name", "user_id", "y_bin"])
        return X.model_name.map(self.tasas_).fillna(self.p0_).to_numpy(dtype=float)[:, None]

    def get_feature_names_out(self, input_features=None):
        return np.array(["tasa_insat_modelo_te"], dtype=object)


class TemaTarea(BaseEstimator, TransformerMixin):
    """KMeans (k temas) sobre el embedding del primer mensaje del usuario; salida one-hot.

    Se ajusta con las conversaciones ÚNICAS del fold de entrenamiento (cada conversación
    pesa igual aunque tenga muchos turnos). No usa etiquetas.
    """

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, X, y=None):
        E = np.unique(np.asarray(X, dtype=np.float32), axis=0)
        self.km_ = KMeans(n_clusters=self.k, n_init=5, random_state=SEED).fit(E)
        return self

    def transform(self, X):
        lab = self.km_.predict(np.asarray(X, dtype=np.float32))
        return np.eye(self.k)[lab]

    def get_feature_names_out(self, input_features=None):
        return np.array([f"tema_{i}" for i in range(self.k)], dtype=object)


# Bloque de texto T: campos y número de componentes SVD (opciones de la 1.ª iteración)
TEXTO_SVD = {"asst_text": 100, "user_text": 40, "first_user_text": 20}


class TextoSVD(BaseEstimator, TransformerMixin):
    """TF-IDF (texto crudo, n-gramas 1–3, min_df = 5) → SVD truncada → z-score de un campo de texto.

    El vocabulario, los pesos IDF, la SVD y el escalado se ajustan solo con el fold de entrenamiento.
    """

    def __init__(self, campo: str = "asst_text", k: int = 100):
        self.campo, self.k = campo, k

    def _texto(self, X):
        s = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
        return s.fillna("").astype(str)

    def fit(self, X, y=None):
        t = self._texto(X)
        self.tfidf_ = TfidfVectorizer(ngram_range=(1, 3), min_df=5, max_df=0.95, sublinear_tf=False,
                                      token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32).fit(t)
        Z = self.tfidf_.transform(t)
        self.svd_ = TruncatedSVD(self.k, random_state=SEED).fit(Z)
        self.escala_ = StandardScaler().fit(self.svd_.transform(Z))
        return self

    def transform(self, X):
        return self.escala_.transform(self.svd_.transform(self.tfidf_.transform(self._texto(X))))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"svd_{self.campo}_{i}" for i in range(self.k)], dtype=object)


# ---------------------------------------------------------------------------
# Preprocesador a partir de una lista de features
# ---------------------------------------------------------------------------
_TIPO = dict(zip(CATALOGO.feature, CATALOGO.tipo))


def construir_preprocesador(features: list[str], alpha: float = 3.0, k_tema: int = 10) -> ColumnTransformer:
    """ColumnTransformer sin ajustar para las features pedidas (nombres del catálogo)."""
    desconocidas = [f for f in features if f not in _TIPO]
    if desconocidas:
        raise ValueError(f"Features fuera del catálogo: {desconocidas}")
    num = [f for f in features if _TIPO[f] == "num"]
    bina = [f for f in features if _TIPO[f] == "bin"]
    cat = [f for f in features if _TIPO[f] == "cat"]
    hist = tuple(f for f in HistorialSuavizado.SALIDAS if f in features)
    t = []
    if num:
        t.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
    if bina:
        t.append(("bin", SimpleImputer(strategy="constant", fill_value=0), bina))
    if cat:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    if hist:
        t.append(("hist", make_pipeline(HistorialSuavizado(alpha, hist), StandardScaler()), HIST_CRUDAS))
    ix = tuple(f for f in Interacciones.SALIDAS if f in features)
    if ix:
        t.append(("ix", make_pipeline(Interacciones(alpha, ix), StandardScaler()), IX_ENTRADAS))
    if "resp_largo_vs_modelo" in features:
        t.append(("largo_modelo", LargoVsModelo(), ["model_name", "resp_log_palabras"]))
    if "tasa_insat_modelo_te" in features:
        t.append(("tasa_modelo", make_pipeline(TasaInsatModelo(), StandardScaler()), ["model_name", "user_id", "y_bin"]))
    if "tema_tarea" in features:
        t.append(("tema", TemaTarea(k_tema), EMB_TEMA))
    if "texto_svd" in features:
        for campo, k in TEXTO_SVD.items():
            t.append((f"svd_{campo}", TextoSVD(campo, k), [campo]))
    return ColumnTransformer(t, remainder="drop", sparse_threshold=0, verbose_feature_names_out=False)


def columnas_entrada(features: list[str]) -> list[str]:
    """Columnas del DataFrame que necesita el preprocesador (features + insumos)."""
    cols = [f for f in features if _TIPO[f] in ("num", "bin", "cat")]
    if any(f in HistorialSuavizado.SALIDAS for f in features):
        cols += HIST_CRUDAS
    if any(f in Interacciones.SALIDAS for f in features):
        cols += IX_ENTRADAS
    if "resp_largo_vs_modelo" in features:
        cols += ["model_name", "resp_log_palabras"]
    if "tasa_insat_modelo_te" in features:
        cols += ["model_name", "user_id", "y_bin"]
    if "tema_tarea" in features:
        cols += EMB_TEMA
    if "texto_svd" in features:
        cols += list(TEXTO_SVD)
    return list(dict.fromkeys(cols))
