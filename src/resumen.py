"""Métricas de la CV anidada a partir de las predicciones externas (cada fila predicha una vez).

- Métricas agregadas sobre las 5,562 predicciones externas, con IC 95% por bootstrap de usuarios.
- Media ± DE entre los 5 folds externos (variabilidad del procedimiento).
- Comparaciones pareadas (mismas filas) con bootstrap de usuarios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from datos import REACTION_LABELS
from evaluacion import bootstrap_diferencia, metrica_f1, metricas_completas

CLASES = {"binaria": ["satisfecho", "insatisfecho"], "cinco_clases": REACTION_LABELS, "jerarquica": REACTION_LABELS}


def sub(P: pd.DataFrame, version: str, escenario: str = "usuario_conocido") -> pd.DataFrame:
    return P[(P.version == version) & (P.escenario == escenario)].reset_index(drop=True)


def puntajes(d: pd.DataFrame, version: str) -> np.ndarray:
    return d[[f"s_{c}" for c in CLASES[version]]].to_numpy()


def metricas(P: pd.DataFrame, version: str, escenario: str = "usuario_conocido", B: int = 1000) -> dict:
    d = sub(P, version, escenario)
    clases = CLASES[version]
    m = metricas_completas(d.y, puntajes(d, version), d.pred_regla, d.user_id, clases, B)
    m["f1_macro_argmax"] = metrica_f1(len(clases))(d.y.to_numpy(), d.pred_argmax.to_numpy())
    por_fold = []
    for k, g in d.groupby("fold_externo"):
        mk = metricas_completas(g.y, puntajes(g, version), g.pred_regla, g.user_id, clases, B=50)
        por_fold.append({"fold_externo": k, "pr_auc": mk["pr_auc"], "f1_macro": mk["f1_macro"]})
    pf = pd.DataFrame(por_fold)
    m.update({"f1_macro_media_folds": pf.f1_macro.mean(), "f1_macro_de_folds": pf.f1_macro.std(),
              "pr_auc_media_folds": pf.pr_auc.mean(), "pr_auc_de_folds": pf.pr_auc.std(), "n": len(d),
              "version": version, "escenario": escenario})
    return m


def metricas_curso(d: pd.DataFrame, version: str, B: int = 1000) -> dict:
    """Métricas obligatorias del curso sobre un conjunto de predicciones (una versión, un escenario):
    exactitud, precisión, recall, F1 macro y ponderado, AUC-ROC y PR-AUC (macro uno-contra-resto en
    multiclase; de 'insatisfecho' en binaria). IC 95% por bootstrap de usuarios para F1 macro y AUC."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    from evaluacion import ap_bin, ap_macro, bootstrap, roc_bin, roc_macro

    K = len(CLASES[version])
    y, pred, S = d.y.to_numpy(), d.pred_regla.to_numpy(), puntajes(d, version)
    fn_roc, fn_ap = (roc_bin, ap_bin) if K == 2 else (roc_macro, ap_macro)
    f1 = bootstrap(metrica_f1(K), y, pred, d.user_id, B)
    roc = bootstrap(fn_roc, y, S, d.user_id, B)
    pr = bootstrap(fn_ap, y, S, d.user_id, B)
    kw = {"labels": list(range(K)), "zero_division": 0}
    return {"n": len(d), "exactitud": accuracy_score(y, pred),
            "precision_macro": precision_score(y, pred, average="macro", **kw),
            "recall_macro": recall_score(y, pred, average="macro", **kw),
            "f1_macro": f1["valor"], "f1_macro_inf": f1["ic_inf"], "f1_macro_sup": f1["ic_sup"],
            "f1_ponderado": f1_score(y, pred, average="weighted", **kw),
            "roc_auc": roc["valor"], "roc_auc_inf": roc["ic_inf"], "roc_auc_sup": roc["ic_sup"],
            "pr_auc": pr["valor"], "pr_auc_inf": pr["ic_inf"], "pr_auc_sup": pr["ic_sup"]}


def diferencia_f1(P: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], B: int = 1000) -> dict:
    """F1 macro de (versión, escenario) a − b sobre las mismas filas (bootstrap pareado por usuario)."""
    da, db = sub(P, *a), sub(P, *b)
    clave = ["conv_id", "turn"]
    m = da.merge(db, on=clave, suffixes=("_a", "_b"))
    assert len(m) == len(da) == len(db)
    K = len(CLASES[a[0]])
    return bootstrap_diferencia(metrica_f1(K), m.y_a.to_numpy(), m.pred_regla_a.to_numpy(), m.pred_regla_b.to_numpy(),
                                m.user_id_a, B)
