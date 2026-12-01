"""Validación cruzada ANIDADA sobre todos los usuarios (971 usuarios, 5,562 respuestas).

Fold externo k (agrupado por usuario; estratificado por y5):
  - entrenamiento externo = 4/5 de los usuarios; prueba externa = 1/5 (nunca vista).
  - Dentro del entrenamiento externo, y SOLO con él:
      1. folds internos (3, agrupados por usuario);
      2. selección de features (redundancia + estabilidad L1);
      3. por versión: búsqueda de hiperparámetros de los 12 modelos con los folds internos,
         OOF internos, regla de decisión y elección del modelo final, sin y con el bloque de texto
         (TF-IDF → SVD); el texto entra solo si el IC 95% de la mejora en F1 macro OOF excluye 0;
      4. jerárquica (etapa 1 × etapa 2) con su regla de decisión;
      5. escenario "usuario nuevo" (sin historial ni interacciones);
      6. comparación: la clasificación directa con features elegidas SIN las interacciones centradas.
  - El modelo final de cada versión se ajusta con todo el entrenamiento externo y predice la
    prueba externa con la regla elegida en los OOF internos. También se guardan sus predicciones
    sobre el propio entrenamiento externo (métricas de entrenamiento, por resustitución).
Las predicciones externas de los 5 folds cubren cada fila exactamente una vez.
"""
from __future__ import annotations

import logging
import time


import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import PROCESSED_DIR, SEED
from evaluacion import bootstrap_diferencia, metrica_f1
from experimento import Cronometro, Version, jerarquica
from features import CATALOGO
from modelos import MODELOS, CacheFolds, X_de
from seleccion import seleccionar

log = logging.getLogger("modelado")
GRUPO = dict(zip(CATALOGO.feature, CATALOGO.grupo))
NUEVAS = [f for f in CATALOGO.feature if f.startswith("ix_")]  # interacciones centradas
TEXTO = "texto_svd"  # bloque T (TF-IDF → SVD): entra o sale completo, no pasa por la selección
CANDIDATAS = [f for f in CATALOGO.feature if GRUPO[f] != "T"]
CANDIDATAS_FASE1 = [f for f in CANDIDATAS if f not in NUEVAS]
RUTA_FOLDS = PROCESSED_DIR / "folds_externos.csv"


def crear_folds_externos(df: pd.DataFrame, n: int = 5, seed: int = SEED) -> pd.Series:
    """Fold externo por fila (agrupado por usuario, estratificado por y5). Se guarda por usuario."""
    sgk = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    f = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgk.split(df, df.y5, df.user_id)):
        f[te] = k
    por_usuario = pd.DataFrame({"user_id": df.user_id, "fold_externo": f}).drop_duplicates("user_id")
    assert por_usuario.user_id.is_unique
    por_usuario.sort_values("user_id").to_csv(RUTA_FOLDS, index=False)
    return pd.Series(f, index=df.index, name="fold_externo")


def folds_externos(df: pd.DataFrame, n: int = 5) -> pd.Series:
    if not RUTA_FOLDS.exists():
        return crear_folds_externos(df, n)
    m = pd.read_csv(RUTA_FOLDS).set_index("user_id").fold_externo
    return df.user_id.map(m).rename("fold_externo")


def folds_internos(tr: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    sgk = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    f = np.full(len(tr), -1)
    for k, (_, va) in enumerate(sgk.split(tr, tr.y5, tr.user_id)):
        f[va] = k
    return f


def sin_historial(features: list[str]) -> list[str]:
    return [f for f in features if GRUPO[f] not in ("H", "I")]


def elegir_texto(v_sin: Version, v_con: Version, B: int) -> tuple[bool, dict]:
    """El bloque de texto entra solo si el mejor modelo con texto supera al mejor sin texto en F1 macro
    OOF interno y el IC 95% de la diferencia (bootstrap pareado de usuarios) no incluye 0."""
    def pred(v):
        return v.modelos[v.final]["regla"].predecir(v.modelos[v.final]["S_oof"])
    d = bootstrap_diferencia(metrica_f1(v_sin.K), v_sin.y_tr, pred(v_con), pred(v_sin), v_sin.tr.user_id, B)
    return bool(d["ic_inf"] > 0), d


def procedimiento(tr: pd.DataFrame, te: pd.DataFrame, cfg: dict, crono: Cronometro, crono_sel: Cronometro,
                  k: int, modelos: list[str] = MODELOS, presupuesto_s: float | None = None,
                  completo: bool = True) -> dict:
    """Todo el procedimiento con `tr`; predicciones de `te`. `completo=False` (ajuste final con
    todos los usuarios) solo selecciona features y elige/ajusta modelos de binaria y directa."""
    tr = tr.reset_index(drop=True).copy()
    te = te.reset_index(drop=True).copy()
    tr["fold_int"] = folds_internos(tr, cfg["anidada"]["folds_internos"], SEED + 10 + max(k, 0))
    assert not set(tr.user_id) & set(te.user_id), "usuario en entrenamiento y prueba del mismo fold"

    t0 = time.time()
    sel = seleccionar(tr, CANDIDATAS, cfg["seleccion"], SEED + max(k, 0))
    crono_sel.registrar(k, "seleccion", "estabilidad_l1", "con_interacciones", time.time() - t0)
    feats = sel["finales"]
    log.info("[fold %s] %d features (%d interacciones): %s", k, len(feats), len(set(feats) & set(NUEVAS)),
             sorted(set(feats) & set(NUEVAS)))
    out = {"features": feats, "seleccion": sel, "predicciones": [], "internas": [], "decisiones": {}}

    reparto = {"binaria": 0.35, "cinco_clases": 0.45, "etapa2_tipo_queja": 0.20}
    versiones = cfg["versiones"] if completo else {v: cfg["versiones"][v] for v in ("binaria", "cinco_clases")}
    caches = {}

    def cache_de(fs, filas):
        """Matrices preprocesadas por fold interno; binaria y directa comparten filas, así que comparten caché."""
        if filas == "insatisfechas":
            return None
        if tuple(fs) not in caches:
            caches[tuple(fs)] = CacheFolds(fs, X_de(tr, fs), tr.fold_int)
            crono.registrar(k, "todas", "preprocesamiento", f"cache_{len(fs)}", caches[tuple(fs)].t_pre)
        return caches[tuple(fs)]

    # ---- Cada versión: 12 modelos sin el bloque de texto y 12 con él; el texto entra solo si mejora
    V, texto = {}, {}
    for nombre, cv in versiones.items():
        par = {}
        for con_t, fs in ((False, feats), (True, feats + [TEXTO])):
            v = Version(nombre, cv, tr, te, fs, fold_ext=k, cache=cache_de(fs, cv["filas"]))
            v.ajustar_modelos(crono, modelos, presupuesto_s=None if presupuesto_s is None else presupuesto_s * reparto[nombre])
            out["internas"].append(v.tabla_interna())
            v.elegir_final(B=cfg["anidada"]["bootstrap_eleccion"])
            par[con_t] = v
        usa, d = elegir_texto(par[False], par[True], cfg["anidada"]["bootstrap_eleccion"])
        V[nombre] = par[usa]
        texto[nombre] = {"con_texto": usa, "dif_f1_con_menos_sin": d["dif"], "ic_inf": d["ic_inf"], "ic_sup": d["ic_sup"],
                         "final_sin_texto": par[False].final, "final_con_texto": par[True].final}
        log.info("[fold %s] %s → final %s %s texto (F1 OOF con − sin texto %+.3f [%+.3f, %+.3f])", k, nombre,
                 V[nombre].final, "con" if usa else "sin", d["dif"], d["ic_inf"], d["ic_sup"])
    out["decisiones"]["finales"] = {n: v.final for n, v in V.items()}
    out["decisiones"]["params"] = {n: V[n].modelos[V[n].final]["params"] for n in V}
    out["decisiones"]["reglas"] = {n: V[n].modelos[V[n].final]["regla"].a_dict() for n in V}
    out["decisiones"]["texto"] = texto
    out["decisiones"]["features_version"] = {n: V[n].features for n in V}
    out["versiones"] = V
    if not completo:
        return out

    out["predicciones_entrenamiento"] = []
    for n in ("binaria", "cinco_clases"):
        out["predicciones"].append(V[n].predicciones_final(crono))
        out["predicciones_entrenamiento"].append(V[n].predicciones_entrenamiento(crono))
    pj, dj, pj_tr = jerarquica(V["binaria"], V["etapa2_tipo_queja"], V["cinco_clases"], crono)
    out["predicciones"].append(pj)
    out["predicciones_entrenamiento"].append(pj_tr)
    out["decisiones"]["jerarquica"] = dj

    # ---- Escenario usuario nuevo (sin H ni I): mismos modelos, hiperparámetros y decisión de texto
    Vn = {}
    elegir = {"binaria": sorted({V["binaria"].final, dj["etapa1"]}), "cinco_clases": [V["cinco_clases"].final],
              "etapa2_tipo_queja": [dj["etapa2"]]}
    for nombre, cv in cfg["versiones"].items():
        fn = sin_historial(V[nombre].features)
        vn = Version(nombre, cv, tr, te, fn, fold_ext=k, escenario="usuario_nuevo", cache=cache_de(fn, cv["filas"]))
        vn.ajustar_modelos(crono, elegir[nombre], params={m: V[nombre].modelos[m]["params"] for m in elegir[nombre]})
        vn.tabla_interna()
        Vn[nombre] = vn
    out["predicciones"].append(Vn["binaria"].predicciones_final(crono, V["binaria"].final))
    out["predicciones"].append(Vn["cinco_clases"].predicciones_final(crono, V["cinco_clases"].final))
    pjn, _, _ = jerarquica(Vn["binaria"], Vn["etapa2_tipo_queja"], Vn["cinco_clases"], crono, dj["etapa1"], dj["etapa2"])
    pjn["escenario"] = "usuario_nuevo"
    out["predicciones"].append(pjn)

    # ---- Comparación: directa con features elegidas SIN las interacciones (mismo modelo, re-buscado)
    t0 = time.time()
    cfg_c = dict(cfg["seleccion"], n_boot_estabilidad=cfg["anidada"]["n_boot_comparacion"])
    sel_f1 = seleccionar(tr, CANDIDATAS_FASE1, cfg_c, SEED + 50 + k)
    crono_sel.registrar(k, "seleccion", "estabilidad_l1", "sin_interacciones", time.time() - t0)
    fs_c = sel_f1["finales"] + ([TEXTO] if texto["cinco_clases"]["con_texto"] else [])
    vc = Version("cinco_clases", cfg["versiones"]["cinco_clases"], tr, te, fs_c, fold_ext=k,
                 escenario="sin_interacciones")
    vc.ajustar_modelos(crono, [V["cinco_clases"].final])
    vc.tabla_interna()
    pc = vc.predicciones_final(crono, V["cinco_clases"].final)
    out["predicciones"].append(pc)
    out["features_sin_interacciones"] = fs_c
    out["internas"] += [vn.t_int for vn in Vn.values()] + [vc.t_int]
    return out
