"""Análisis complementarios sobre la CV anidada: escalera de baselines, prueba de permutación,
curvas de validación y de aprendizaje, curva k del historial y SHAP.

Todos los que reentrenan usan el PROCEDIMIENTO FIJO de cada fold externo k, tomado de
`results/anidada/decisiones.json`: las features, el modelo y los hiperparámetros que la CV
anidada eligió con el entrenamiento de ese fold. Dentro de cada fold se repite lo mismo que en
la corrida principal: folds internos → puntajes OOF → regla de decisión → ajuste con todo el
entrenamiento externo → predicción de la prueba externa. Nada se elige mirando la prueba.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from anidada import GRUPO, folds_internos
from config import SEED
from decision import ReglaDecision
from evaluacion import ap_bin, ap_macro, bootstrap, bootstrap_diferencia, metrica_f1, roc_bin
from modelos import X_de, ajustar, oof, pipeline, puntajes

CLASES5 = ["explicit_affirmation", "content_relevance", "presentation_style", "scope_fit", "partial_satisfaction"]
VERSIONES = {"binaria": {"objetivo": "y_bin", "K": 2}, "cinco_clases": {"objetivo": "y5", "K": 5}}


def objetivo(df: pd.DataFrame, version: str) -> np.ndarray:
    if version == "binaria":
        return df.y_bin.to_numpy()
    return df.y5.map({c: i for i, c in enumerate(CLASES5)}).to_numpy()


def ap(y, S, w=None) -> float:
    """PR-AUC: binaria = de la clase 'insatisfecho'; multiclase = macro uno-contra-resto."""
    return ap_bin(y, S, w) if S.shape[1] == 2 else ap_macro(y, S, w)


# ---------------------------------------------------------------------------
# Procedimiento fijo de un fold externo
# ---------------------------------------------------------------------------
def un_fold(tr: pd.DataFrame, te: pd.DataFrame, version: str, features: list[str], modelo: str, params: dict,
            k: int, n_folds_int: int = 3, n_jobs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Regla con OOF internos, ajuste con todo `tr`; devuelve (puntajes, predicción) de `te`."""
    K = VERSIONES[version]["K"]
    tr = tr.reset_index(drop=True)
    y_tr = objetivo(tr, version)
    fold_int = folds_internos(tr, n_folds_int, SEED + 10 + k)
    est = pipeline(features, modelo, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S_oof, _ = oof(est, X_de(tr, features), y_tr, fold_int, K, n_jobs=n_jobs)
        regla = ReglaDecision(K).ajustar(y_tr, S_oof)
        m, _ = ajustar(est, X_de(tr, features), y_tr)
        S = puntajes(m, X_de(te, features))
    return S, regla.predecir(S)


def procedimiento_fijo(df: pd.DataFrame, decisiones: dict, version: str, features_de=None, n_jobs: int = 8) -> pd.DataFrame:
    """Predicciones externas (5 folds) con el procedimiento fijo: las features que usó la versión en
    cada fold (con o sin el bloque de texto). `features_de(k, seleccionadas)` arma otra lista a partir de
    las features seleccionadas del fold (p. ej. los escalones de la escalera)."""
    filas = []
    for k in sorted(df.fold_externo.unique()):
        d = decisiones[str(k)]
        feats = d["features_version"][version]
        if features_de is not None:
            feats = features_de(k, d["features"])
        tr, te = df[df.fold_externo != k], df[df.fold_externo == k]
        S, pred = un_fold(tr, te, version, feats, d["finales"][version], d["params"][version], k, n_jobs=n_jobs)
        filas.append(pd.DataFrame({"conv_id": te.conv_id.to_numpy(), "turn": te.turn.to_numpy(),
                                   "user_id": te.user_id.to_numpy(), "fold_externo": k,
                                   "y": objetivo(te, version), "pred": pred,
                                   **{f"s{j}": S[:, j] for j in range(S.shape[1])}}))
    return pd.concat(filas, ignore_index=True)


def _S(p: pd.DataFrame) -> np.ndarray:
    return p[[c for c in p.columns if c.startswith("s") and c[1:].isdigit()]].to_numpy()


# ---------------------------------------------------------------------------
# 1. Escalera de baselines (bloques acumulados)
# ---------------------------------------------------------------------------
ESCALONES = [("contexto (X)", ["X"]), ("+ historial (H)", ["X", "H"]), ("+ petición (P)", ["X", "H", "P"]),
             ("+ contenido (C)", ["X", "H", "P", "C"]), ("+ estilo (E)", ["X", "H", "P", "C", "E"]),
             ("+ alcance (A)", ["X", "H", "P", "C", "E", "A"]), ("+ interacciones (I)", ["X", "H", "P", "C", "E", "A", "I"]),
             ("+ texto (T)", ["X", "H", "P", "C", "E", "A", "I", "T"])]


def escalera(df: pd.DataFrame, decisiones: dict, version: str, B: int = 1000) -> pd.DataFrame:
    """Mayoría y luego bloques acumulados de features (las seleccionadas en cada fold), con el modelo y los
    hiperparámetros elegidos en ese fold y la regla reajustada en sus folds internos. El último escalón
    agrega siempre el bloque de texto, aunque el fold no lo haya elegido."""
    K = VERSIONES[version]["K"]
    y = objetivo(df, version)
    # escalón 0: siempre la clase mayoritaria (puntaje = proporciones del entrenamiento externo)
    S0 = np.zeros((len(df), K))
    for k in sorted(df.fold_externo.unique()):
        en_k = (df.fold_externo == k).to_numpy()
        S0[en_k] = np.bincount(y[~en_k], minlength=K) / (~en_k).sum()
    previo = {"S": S0, "pred": S0.argmax(axis=1)}
    filas = [_fila_escalon("mayoría", "—", y, previo, None, df.user_id, K, B)]
    orden = df[["conv_id", "turn"]].reset_index(drop=True)
    for nombre, grupos in ESCALONES:
        p = procedimiento_fijo(df, decisiones, version,
                               lambda k, f, g=grupos: [x for x in f if GRUPO[x] in g] + (["texto_svd"] if "T" in g else []))
        p = orden.merge(p, on=["conv_id", "turn"], how="left")
        actual = {"S": _S(p), "pred": p.pred.to_numpy()}
        filas.append(_fila_escalon(nombre, " + ".join(grupos), y, actual, previo, df.user_id, K, B))
        previo = actual
    return pd.DataFrame(filas)


def _fila_escalon(nombre, bloques, y, actual, previo, grupos, K, B):
    f1 = metrica_f1(K)
    a = bootstrap(ap, y, actual["S"], grupos, B)
    b = bootstrap(f1, y, actual["pred"], grupos, B)
    fila = {"escalon": nombre, "bloques": bloques, "pr_auc": a["valor"], "pr_auc_inf": a["ic_inf"],
            "pr_auc_sup": a["ic_sup"], "f1_macro": b["valor"], "f1_macro_inf": b["ic_inf"], "f1_macro_sup": b["ic_sup"]}
    if previo is not None:
        d = bootstrap_diferencia(f1, y, actual["pred"], previo["pred"], grupos, B)
        fila.update({"dif_f1_vs_anterior": d["dif"], "dif_inf": d["ic_inf"], "dif_sup": d["ic_sup"]})
    return fila


# ---------------------------------------------------------------------------
# 2. Prueba de permutación de etiquetas
# ---------------------------------------------------------------------------
def permutacion(df: pd.DataFrame, decisiones: dict, version: str, n_perm: int, observado: dict,
                seed: int = SEED) -> pd.DataFrame:
    """Repite el procedimiento fijo con la etiqueta permutada al azar entre todas las filas.

    Si el modelo no aprendiera nada, el F1 macro observado sería uno más de la distribución nula.
    p = (1 + #{nulo ≥ observado}) / (1 + n_perm).
    """
    import joblib

    from transformadores import columnas_entrada

    # solo las columnas que se usan (para mandar menos datos a cada proceso)
    cols = {"conv_id", "turn", "user_id", "fold_externo", "y5", "y_bin"}
    for k in df.fold_externo.unique():
        cols |= set(columnas_entrada(decisiones[str(k)]["features_version"][version]))
    d = df[sorted(cols)]
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(d)) for _ in range(n_perm)]
    filas = joblib.Parallel(n_jobs=8)(joblib.delayed(_una_permutacion)(d, decisiones, version, perm, b)
                                      for b, perm in enumerate(perms))
    nulo = pd.DataFrame(filas)
    for m in ("f1_macro", "pr_auc"):
        nulo[f"{m}_observado"] = observado[m]
        nulo[f"p_valor_{m}"] = (1 + (nulo[m] >= observado[m]).sum()) / (1 + n_perm)
    return nulo


def _una_permutacion(d: pd.DataFrame, decisiones: dict, version: str, perm: np.ndarray, b: int) -> dict:
    dp = d.copy()
    dp["y5"] = d.y5.to_numpy()[perm]
    dp["y_bin"] = (dp.y5 != "explicit_affirmation").astype(int)
    p = procedimiento_fijo(dp, decisiones, version, n_jobs=1)    # ya se paraleliza entre permutaciones
    K = VERSIONES[version]["K"]
    return {"permutacion": b, "f1_macro": metrica_f1(K)(p.y.to_numpy(), p.pred.to_numpy()),
            "pr_auc": ap(p.y.to_numpy(), _S(p))}


# ---------------------------------------------------------------------------
# 3. Curvas de validación y de aprendizaje (modelo del ajuste final, features de cada fold)
# ---------------------------------------------------------------------------
REJILLAS = {"LogisticRegression": ("C", [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]),
            "LinearDiscriminantAnalysis": ("shrinkage", [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95]),
            "LinearSVC": ("C", [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]),
            "RidgeClassifier": ("alpha", [0.01, 0.1, 1, 10, 100, 1000])}


def _ajustar_puntuar(tr, te, version, feats, modelo, params):
    m, _ = ajustar(pipeline(feats, modelo, params), X_de(tr, feats), objetivo(tr, version))
    return ap(objetivo(tr, version), puntajes(m, X_de(tr, feats))), ap(objetivo(te, version), puntajes(m, X_de(te, feats)))


def curva_validacion(df: pd.DataFrame, decisiones: dict, version: str) -> pd.DataFrame:
    """PR-AUC de entrenamiento y de prueba externa al mover el hiperparámetro principal del modelo
    elegido en el ajuste final (las demás opciones, como el peso de clases, se dejan fijas)."""
    modelo = decisiones["final_todos"]["finales"][version]
    params = dict(decisiones["final_todos"]["params"][version])
    nombre, valores = REJILLAS[modelo]
    filas = []
    for v in valores:
        for k in sorted(df.fold_externo.unique()):
            tr, te = df[df.fold_externo != k], df[df.fold_externo == k]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a, b = _ajustar_puntuar(tr, te, version, decisiones[str(k)]["features_version"][version], modelo, {**params, nombre: v})
            filas.append({"modelo": modelo, "hiperparametro": nombre, "valor": v, "fold_externo": k,
                          "pr_auc_entrenamiento": a, "pr_auc_prueba": b})
    return pd.DataFrame(filas)


def curva_aprendizaje(df: pd.DataFrame, decisiones: dict, version: str,
                      fracciones=(0.1, 0.2, 0.35, 0.5, 0.75, 1.0), seed: int = SEED) -> pd.DataFrame:
    """PR-AUC al entrenar con una fracción de los usuarios del entrenamiento externo (modelo y
    parámetros del ajuste final, features de cada fold); se evalúa en toda la prueba externa."""
    modelo = decisiones["final_todos"]["finales"][version]
    params = decisiones["final_todos"]["params"][version]
    rng = np.random.default_rng(seed)
    filas = []
    for k in sorted(df.fold_externo.unique()):
        tr, te = df[df.fold_externo != k], df[df.fold_externo == k]
        usuarios = rng.permutation(tr.user_id.unique())
        for fr in fracciones:
            sub = tr[tr.user_id.isin(usuarios[: max(10, int(round(fr * len(usuarios))))])]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a, b = _ajustar_puntuar(sub, te, version, decisiones[str(k)]["features_version"][version], modelo, params)
            filas.append({"modelo": modelo, "fraccion_usuarios": fr, "n_usuarios": sub.user_id.nunique(),
                          "n_filas": len(sub), "fold_externo": k, "pr_auc_entrenamiento": a, "pr_auc_prueba": b})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 4. Curva k: valor del historial según cuántas reacciones previas tiene el usuario
# ---------------------------------------------------------------------------
TRAMOS_K = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3–4"), (5, 9, "5–9"), (10, 10_000, "10+")]


def curva_k(P: pd.DataFrame, tabla: pd.DataFrame, version: str, clases: list[str], B: int = 1000) -> pd.DataFrame:
    """Mismas filas con el modelo completo (usuario conocido) y sin historial (usuario nuevo), por tramo de k."""
    k = tabla[["conv_id", "turn", "h_u_k"]]
    con = P[(P.version == version) & (P.escenario == "usuario_conocido")].merge(k, on=["conv_id", "turn"])
    sin = P[(P.version == version) & (P.escenario == "usuario_nuevo")]
    m = con.merge(sin, on=["conv_id", "turn"], suffixes=("_con", "_sin"))
    K = len(clases)
    f1 = metrica_f1(K)
    filas = []
    for a, b, nombre in TRAMOS_K:
        g = m[(m.h_u_k >= a) & (m.h_u_k <= b)]
        y = g.y_con.to_numpy()
        fila = {"tramo_k": nombre, "n_filas": len(g), "n_usuarios": g.user_id_con.nunique()}
        for esc in ("con", "sin"):
            r = bootstrap(f1, y, g[f"pred_regla_{esc}"].to_numpy(), g.user_id_con, B)
            fila.update({f"f1_{esc}": r["valor"], f"f1_{esc}_inf": r["ic_inf"], f"f1_{esc}_sup": r["ic_sup"]})
        d = bootstrap_diferencia(f1, y, g.pred_regla_con.to_numpy(), g.pred_regla_sin.to_numpy(), g.user_id_con, B)
        fila.update({"dif": d["dif"], "dif_inf": d["ic_inf"], "dif_sup": d["ic_sup"]})
        if K == 2:
            for esc in ("con", "sin"):
                fila[f"roc_auc_{esc}"] = roc_bin(y, g[[f"s_satisfecho_{esc}", f"s_insatisfecho_{esc}"]].to_numpy())
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 5. SHAP de los modelos finales (lineales; ajustados con todos los usuarios)
# ---------------------------------------------------------------------------
def shap_modelo_final(m: dict, tabla: pd.DataFrame, n_fondo: int = 500, seed: int = SEED):
    """Valores SHAP (LinearExplainer, fondo = muestra de las filas) sobre la matriz preprocesada.

    Devuelve (valores, Z, nombres): valores con forma (n, p) en binaria o (n, p, K) en multiclase.
    """
    import shap

    pre, est = m["modelo"].named_steps["pre"], m["modelo"].named_steps["modelo"]
    Z = pd.DataFrame(pre.transform(X_de(tabla, m["features"])), columns=pre.get_feature_names_out())
    fondo = Z.sample(min(n_fondo, len(Z)), random_state=seed)
    ex = shap.LinearExplainer(est, shap.maskers.Independent(fondo.to_numpy(), max_samples=len(fondo)))
    valores = ex(Z.to_numpy())
    return valores, Z, list(Z.columns)


def nombre_feature(columna: str) -> str:
    """Columna preprocesada → feature del catálogo (tema_3 → tema_tarea, etc.)."""
    if columna.startswith("tema_"):
        return "tema_tarea"
    if columna.startswith("conv_prev_reaction"):
        return "conv_prev_reaction"
    if columna.startswith("svd_"):
        return "texto_svd"
    return columna


def shap_por_bloque(valores: np.ndarray, columnas: list[str]) -> pd.Series:
    """Proporción del |SHAP| medio que aporta cada grupo de features (suma 1)."""
    v = np.abs(valores)
    if v.ndim == 3:
        v = v.mean(axis=2)
    por_col = pd.Series(v.mean(axis=0), index=columnas)
    por_grupo = por_col.groupby([GRUPO[nombre_feature(c)] for c in columnas]).sum()
    return por_grupo / por_grupo.sum()
