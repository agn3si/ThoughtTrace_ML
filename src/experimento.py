"""Piezas del modelado de P2 (sin stacking), usadas dentro de cada fold externo de la CV anidada.

`Version` = una versión del problema (binaria, cinco_clases o la etapa 2 interna de la
jerárquica) sobre un conjunto de entrenamiento `tr` (con su columna de folds internos,
agrupados por usuario) y un conjunto de prueba `te` (el fold externo):

  1. Para cada modelo de la lista fija: RandomizedSearchCV con los folds internos (PR-AUC).
  2. Puntajes OOF internos con los mejores parámetros → regla de decisión (umbral binario o
     desplazamientos por clase) que maximiza el F1 macro OOF.
  3. Modelo final = mejor F1 macro OOF; si otro más simple es indistinguible (IC de la
     diferencia incluye 0), gana el más simple.
  4. Ajuste con todo `tr` y predicción de `te` con la regla elegida en el paso 2.

`jerarquica()` combina la etapa 1 (binaria) y la etapa 2 (tipo de queja) de forma suave.
"""
from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd

from decision import ReglaDecision, es_probabilidad, jerarquica_suave, predecir_argmax
from evaluacion import ap_bin, ap_macro, bootstrap_diferencia, metrica_f1
from modelos import SIMPLICIDAD, CacheFolds, X_de, ajustar, buscar_rapido, estimador, oof, oof_rapido, pipeline, puntajes

log = logging.getLogger("modelado")
IDS = ["conv_id", "user_id", "turn", "model_name", "y5"]


class Cronometro:
    def __init__(self):
        self.t0 = time.time()
        self.filas = []

    def registrar(self, fold, version, fase, modelo, segundos, **extra):
        self.filas.append({"fold_externo": fold, "version": version, "fase": fase, "modelo": modelo,
                           "segundos": round(segundos, 2), **extra})

    def total(self):
        return time.time() - self.t0

    def tabla(self):
        return pd.DataFrame(self.filas)


def tabla_predicciones(ids: pd.DataFrame, y, S, pred_regla, pred_argmax, clases, **extra) -> pd.DataFrame:
    d = ids.reset_index(drop=True).copy()
    d["y"] = np.asarray(y)
    for k, c in enumerate(clases):
        d[f"s_{c}"] = S[:, k]
    d["pred_regla"] = pred_regla
    d["pred_argmax"] = pred_argmax
    for k, v in extra.items():
        d[k] = v
    return d


class Version:
    def __init__(self, nombre: str, cfg_v: dict, tr: pd.DataFrame, te: pd.DataFrame, features: list[str],
                 col_fold: str = "fold_int", fold_ext: int = -1, escenario: str = "usuario_conocido",
                 cache: CacheFolds | None = None):
        self.nombre, self.features, self.fold_ext, self.escenario = nombre, features, fold_ext, escenario
        self.clases = cfg_v["clases"]
        self.K = len(self.clases)
        if cfg_v["filas"] == "insatisfechas":
            tr, te = tr[tr.y_bin == 1], te[te.y_bin == 1]
        self.tr, self.te = tr.reset_index(drop=True), te.reset_index(drop=True)
        self.fold = self.tr[col_fold].to_numpy()
        self.y_tr, self.y_te = self._y(self.tr, cfg_v["objetivo"]), self._y(self.te, cfg_v["objetivo"])
        self.modelos: dict[str, dict] = {}
        self._cache = cache

    @property
    def cache(self) -> CacheFolds:
        """Matrices preprocesadas por fold interno (se comparten entre versiones con las mismas filas)."""
        if self._cache is None:
            self._cache = CacheFolds(self.features, X_de(self.tr, self.features), self.fold)
        return self._cache

    def _y(self, d, objetivo):
        if objetivo == "y_bin":
            return d.y_bin.to_numpy()
        return d.y5.map({c: i for i, c in enumerate(self.clases)}).to_numpy()

    # ------------------------------------------------------------------ búsqueda + OOF + regla
    def ajustar_modelos(self, crono: Cronometro, modelos: list[str], params: dict | None = None,
                        presupuesto_s: float | None = None):
        t_ini = time.time()
        cache = self.cache
        for nombre in modelos:
            if params is not None:
                info = {"modelo": nombre, "params": params[nombre], "t_busqueda_s": 0.0, "pr_auc_busqueda": np.nan}
            else:
                n_iter = None
                if presupuesto_s is not None and time.time() - t_ini > presupuesto_s:
                    n_iter = 3
                    log.warning("[fold %s/%s] presupuesto excedido: %s con n_iter=3", self.fold_ext, self.nombre, nombre)
                try:
                    info = buscar_rapido(nombre, cache, self.y_tr, n_iter=n_iter)
                except Exception as e:  # noqa: BLE001
                    log.warning("[fold %s/%s] búsqueda de %s falló: %s", self.fold_ext, self.nombre, nombre, e)
                    continue
                info.pop("tabla")
                crono.registrar(self.fold_ext, self.nombre, "busqueda", nombre, info["t_busqueda_s"], n_iter=info["n_iter"])
            S, t_oof = oof_rapido(nombre, info["params"], cache, self.y_tr, self.K)
            crono.registrar(self.fold_ext, self.nombre, "oof_interno", nombre, t_oof)
            regla = ReglaDecision(self.K).ajustar(self.y_tr, S)
            info.update({"S_oof": S, "regla": regla, "t_oof_s": t_oof, "probabilistico": es_probabilidad(S)})
            self.modelos[nombre] = info

    def tabla_interna(self) -> pd.DataFrame:
        """Desempeño de cada modelo en la CV interna (OOF): PR-AUC, F1 macro con regla y con argmax."""
        fn_ap = ap_bin if self.K == 2 else ap_macro
        f1 = metrica_f1(self.K)
        filas = []
        for n, i in self.modelos.items():
            S = i["S_oof"]
            filas.append({"fold_externo": self.fold_ext, "escenario": self.escenario, "version": self.nombre,
                          "con_texto": "texto_svd" in self.features, "modelo": n, "pr_auc_oof": fn_ap(self.y_tr, S),
                          "f1_macro_oof": f1(self.y_tr, i["regla"].predecir(S)),
                          "f1_macro_oof_argmax": f1(self.y_tr, predecir_argmax(S)),
                          "probabilistico": i["probabilistico"], "params": str(i["params"]),
                          "regla": str(i["regla"].a_dict()), "t_busqueda_s": i["t_busqueda_s"], "t_oof_s": i["t_oof_s"]})
        self.t_int = pd.DataFrame(filas).sort_values("f1_macro_oof", ascending=False).reset_index(drop=True)
        return self.t_int

    def elegir_final(self, solo_probabilisticos: bool = False, B: int = 300) -> str:
        t = self.t_int if not solo_probabilisticos else self.t_int[self.t_int.probabilistico]
        if t.empty:
            t = self.t_int
        mejor = t.iloc[0].modelo
        fn = metrica_f1(self.K)
        pm = self.modelos[mejor]["regla"].predecir(self.modelos[mejor]["S_oof"])
        cand = []
        for n in t.modelo:
            if n == mejor:
                cand.append((SIMPLICIDAD.get(n, 9), -t.set_index("modelo").at[n, "f1_macro_oof"], n))
                continue
            pn = self.modelos[n]["regla"].predecir(self.modelos[n]["S_oof"])
            d = bootstrap_diferencia(fn, self.y_tr, pn, pm, self.tr.user_id, B)
            if d["ic_sup"] >= 0:
                cand.append((SIMPLICIDAD.get(n, 9), -t.set_index("modelo").at[n, "f1_macro_oof"], n))
        final = sorted(cand)[0][2]
        if not solo_probabilisticos:
            self.final = final
        return final

    # ------------------------------------------------------------------ fold externo
    def predecir_externo(self, crono: Cronometro, nombre: str) -> np.ndarray:
        info = self.modelos[nombre]
        if "S_te" not in info:
            t0 = time.time()
            pre, Z = self.cache.completo()
            est = estimador(nombre, info["params"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Z, self.y_tr)
            t_fit = time.time() - t0
            t0 = time.time()
            info["S_te"] = puntajes(est, pre.transform(X_de(self.te, self.features))) if len(self.te) else np.zeros((0, self.K))
            info["ajustado"] = (pre, est)
            crono.registrar(self.fold_ext, self.nombre, "ajuste_final", nombre, t_fit)
            crono.registrar(self.fold_ext, self.nombre, "prediccion", nombre, time.time() - t0)
        return info["S_te"]

    def predicciones_final(self, crono: Cronometro, nombre: str | None = None) -> pd.DataFrame:
        nombre = nombre or self.final
        S = self.predecir_externo(crono, nombre)
        regla = self.modelos[nombre]["regla"]
        return tabla_predicciones(self.te[IDS], self.y_te, S, regla.predecir(S), predecir_argmax(S), self.clases,
                                  fold_externo=self.fold_ext, modelo=nombre, escenario=self.escenario,
                                  version=self.nombre)

    def puntajes_entrenamiento(self, crono: Cronometro, nombre: str) -> np.ndarray:
        """Puntajes del modelo final del fold sobre sus PROPIAS filas de entrenamiento (resustitución)."""
        self.predecir_externo(crono, nombre)
        pre, est = self.modelos[nombre]["ajustado"]
        return puntajes(est, self.cache.completo()[1])

    def predicciones_entrenamiento(self, crono: Cronometro, nombre: str | None = None) -> pd.DataFrame:
        """Igual que `predicciones_final`, pero sobre el entrenamiento externo (métricas de entrenamiento)."""
        nombre = nombre or self.final
        S = self.puntajes_entrenamiento(crono, nombre)
        regla = self.modelos[nombre]["regla"]
        return tabla_predicciones(self.tr[IDS], self.y_tr, S, regla.predecir(S), predecir_argmax(S), self.clases,
                                  fold_externo=self.fold_ext, modelo=nombre, escenario=self.escenario,
                                  version=self.nombre)


# ---------------------------------------------------------------------------
# Jerárquica suave
# ---------------------------------------------------------------------------
def jerarquica(v_bin: Version, v_e2: Version, v5: Version, crono: Cronometro, m1: str | None = None,
               m2: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Etapa 1 = mejor modelo probabilístico de la binaria; etapa 2 = mejor probabilístico de la etapa 2.

    OOF interno de la etapa 2 sobre TODAS las filas de entrenamiento: en cada fold interno se
    entrena con las insatisfechas y se predicen todas las filas de validación. Con esos OOF se
    ajustan los desplazamientos, que luego se aplican al fold externo.
    """
    m1 = m1 or v_bin.elegir_final(solo_probabilisticos=True)
    m2 = m2 or v_e2.elegir_final(solo_probabilisticos=True)
    tr, te = v5.tr, v5.te
    p1_oof = v_bin.modelos[m1]["S_oof"][:, 1]
    assert len(p1_oof) == len(tr)
    e2 = pipeline(v_e2.features, m2, v_e2.modelos[m2]["params"])
    y_e2 = tr.y5.map({c: i for i, c in enumerate(v_e2.clases)}).fillna(-1).astype(int).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P2_oof, t_oof = oof(e2, X_de(tr, v_e2.features), y_e2, v5.fold, len(v_e2.clases),
                            filas_ajuste=(tr.y_bin == 1).to_numpy())
    crono.registrar(v5.fold_ext, "jerarquica", "oof_interno_etapa2", m2, t_oof)
    regla = ReglaDecision(5).ajustar(v5.y_tr, jerarquica_suave(p1_oof, P2_oof))
    p1_te = v_bin.predecir_externo(crono, m1)[:, 1]
    tr_ins = tr[tr.y_bin == 1]
    m_e2, t_fit = ajustar(pipeline(v_e2.features, m2, v_e2.modelos[m2]["params"]),
                          X_de(tr_ins, v_e2.features), tr_ins.y5.map({c: i for i, c in enumerate(v_e2.clases)}))
    crono.registrar(v5.fold_ext, "jerarquica", "ajuste_final_etapa2", m2, t_fit)
    S_te = jerarquica_suave(p1_te, puntajes(m_e2, X_de(te, v_e2.features)))
    pred = tabla_predicciones(te[IDS], v5.y_te, S_te, regla.predecir(S_te), predecir_argmax(S_te), v5.clases,
                              fold_externo=v5.fold_ext, modelo=f"{m1} + {m2}", escenario=v5.escenario,
                              version="jerarquica")
    # Mismos modelos y regla sobre las filas de entrenamiento externo (métricas de entrenamiento)
    p1_tr = v_bin.puntajes_entrenamiento(crono, m1)[:, 1]
    S_tr = jerarquica_suave(p1_tr, puntajes(m_e2, X_de(tr, v_e2.features)))
    pred_tr = tabla_predicciones(tr[IDS], v5.y_tr, S_tr, regla.predecir(S_tr), predecir_argmax(S_tr), v5.clases,
                                 fold_externo=v5.fold_ext, modelo=f"{m1} + {m2}", escenario=v5.escenario,
                                 version="jerarquica")
    return pred, {"etapa1": m1, "etapa2": m2, "regla": regla.a_dict()}, pred_tr
