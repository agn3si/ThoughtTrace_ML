"""Proyecto final · ¿Cómo reaccionan las personas a las respuestas de un LLM? (ThoughtTrace)

Clasificación de la reacción del usuario a cada respuesta del asistente: binaria (satisfecho /
insatisfecho), directa de 5 clases y jerárquica, evaluadas con CV anidada agrupada por usuario.

Uso:
    python proyecto_final.py                    corrida completa (≈ 1 h en CPU)
    python proyecto_final.py --rapido           solo tablas y figuras desde results/ (≈ 3–5 min)
    python proyecto_final.py --sin-complementos corrida completa sin escalera, permutación, curvas ni SHAP

Pasos de la corrida completa:
    1. datos: descarga ThoughtTrace si falta, aplana el JSONL y construye la tabla de features
       (embeddings MiniLM en caché; ~8 min la primera vez)
    2. CV anidada: 5 folds externos × (selección de features + 12 modelos con CV interna de 3 folds
       + regla de decisión) → results/anidada/
    3. complementos: escalera de baselines, prueba de permutación, curvas de validación y de
       aprendizaje, curva k y SHAP → results/complementos/
    4. tablas y figuras → reports/tablas/, reports/figuras/

Semilla única: SEED = 42 (src/config.py).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from config import RESULTS_DIR, TABLA_FEATURES, cargar_config, ensure_dirs  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("modelado")
DIR_A = RESULTS_DIR / "anidada"
DIR_C = RESULTS_DIR / "complementos"


# ---------------------------------------------------------------------------
# 1. Datos y tabla de features
# ---------------------------------------------------------------------------
def paso_datos():
    from datos import load_tables
    from embeddings import embeddings_mensajes
    from features import construir_tabla

    t0 = time.time()
    T = load_tables()
    emb = embeddings_mensajes(T["messages"])
    df = construir_tabla(T, emb)
    df.to_parquet(TABLA_FEATURES, index=False)
    log.info("Tabla de features: %d filas, %d usuarios, %d columnas (%.0f s)", len(df), df.user_id.nunique(),
             df.shape[1], time.time() - t0)


# ---------------------------------------------------------------------------
# 2. CV anidada
# ---------------------------------------------------------------------------
def paso_anidada():
    import anidada as an
    from experimento import Cronometro
    from modelos import MODELOS, X_de, ajustar, pipeline

    cfg = cargar_config()
    DIR_A.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TABLA_FEATURES)
    df["fold_externo"] = an.folds_externos(df, cfg["anidada"]["folds_externos"])
    assert (df.groupby("user_id").fold_externo.nunique() == 1).all()
    log.info("CV anidada: %d filas, %d usuarios, folds externos %s", len(df), df.user_id.nunique(),
             df.fold_externo.value_counts().sort_index().to_dict())

    crono, crono_sel = Cronometro(), Cronometro()
    presupuesto_fold = cfg["presupuesto_s"] * 0.85 / cfg["anidada"]["folds_externos"]
    preds, preds_tr, internas, decisiones, sel_rows = [], [], [], {}, []
    for k in range(cfg["anidada"]["folds_externos"]):
        t0 = time.time()
        tr, te = df[df.fold_externo != k], df[df.fold_externo == k]
        r = an.procedimiento(tr, te, cfg, crono, crono_sel, k, MODELOS, presupuesto_s=presupuesto_fold)
        preds += r["predicciones"]
        preds_tr += r["predicciones_entrenamiento"]
        internas += r["internas"]
        decisiones[k] = {"features": r["features"], "features_sin_interacciones": r["features_sin_interacciones"],
                         **r["decisiones"]}
        fr = r["seleccion"]["frecuencias"].reset_index().assign(fold_externo=k)
        fr["elegida"] = fr.feature.isin(r["features"])
        sel_rows.append(fr)
        log.info("== fold %d terminado en %.0f s", k, time.time() - t0)

    # ajuste final con todos los usuarios (para interpretar con SHAP; no se evalúa)
    fin = an.procedimiento(df, df.iloc[:0], cfg, crono, crono_sel, -1, MODELOS, completo=False)
    decisiones["final_todos"] = {"features": fin["features"], **fin["decisiones"]}
    fr = fin["seleccion"]["frecuencias"].reset_index().assign(fold_externo=-1)
    fr["elegida"] = fr.feature.isin(fin["features"])
    sel_rows.append(fr)
    for n in ("binaria", "cinco_clases"):
        v = fin["versiones"][n]
        m, _ = ajustar(pipeline(v.features, v.final, v.modelos[v.final]["params"]),
                       X_de(v.tr, v.features), v.y_tr)
        joblib.dump({"modelo": m, "features": v.features, "regla": v.modelos[v.final]["regla"].a_dict(),
                     "clases": v.clases}, DIR_A / f"modelo_final_{n}.joblib", compress=3)
    internas += fin["internas"]

    P = pd.concat(preds, ignore_index=True)
    for (esc, ver), g in P.groupby(["escenario", "version"]):   # cada fila predicha una sola vez
        assert g.conv_id.astype(str).add("_").add(g.turn.astype(str)).is_unique, (esc, ver)
        if ver != "etapa2_tipo_queja":
            assert len(g) == len(df), (esc, ver, len(g))
    P.to_parquet(DIR_A / "predicciones.parquet", index=False)
    pd.concat(preds_tr, ignore_index=True).to_parquet(DIR_A / "predicciones_entrenamiento.parquet", index=False)
    pd.concat(internas, ignore_index=True).to_csv(DIR_A / "modelos_internos.csv", index=False)
    pd.concat(sel_rows, ignore_index=True).to_csv(DIR_A / "seleccion_por_fold.csv", index=False)
    (DIR_A / "decisiones.json").write_text(json.dumps(decisiones, indent=2, ensure_ascii=False, default=str),
                                           encoding="utf-8")
    t_sel = crono_sel.tabla().segundos.sum()
    log.info("CV anidada lista: selección %.1f min · modelado %.1f min", t_sel / 60, (crono.total() - t_sel) / 60)


# ---------------------------------------------------------------------------
# 3. Análisis complementarios
# ---------------------------------------------------------------------------
def paso_complementos():
    import anidada as an
    import complementos as co
    from evaluacion import metrica_f1
    from resumen import CLASES, puntajes, sub

    cfg = cargar_config()
    DIR_C.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TABLA_FEATURES)
    df["fold_externo"] = an.folds_externos(df)
    D = json.loads((DIR_A / "decisiones.json").read_text(encoding="utf-8"))
    P = pd.read_parquet(DIR_A / "predicciones.parquet")

    for v in ("binaria", "cinco_clases"):
        t0 = time.time()
        co.escalera(df, D, v).to_csv(DIR_C / f"escalera_{v}.csv", index=False)
        log.info("escalera %s (%.0f s)", v, time.time() - t0)

        t0 = time.time()
        d = sub(P, v)
        obs = {"f1_macro": metrica_f1(len(CLASES[v]))(d.y.to_numpy(), d.pred_regla.to_numpy()),
               "pr_auc": co.ap(d.y.to_numpy(), puntajes(d, v))}
        n = cfg["complementos"]["n_permutaciones"]
        co.permutacion(df, D, v, n, obs).to_csv(DIR_C / f"permutacion_{v}.csv", index=False)
        log.info("permutación %s: %d permutaciones (%.0f s)", v, n, time.time() - t0)

        t0 = time.time()
        co.curva_validacion(df, D, v).to_csv(DIR_C / f"curva_validacion_{v}.csv", index=False)
        co.curva_aprendizaje(df, D, v).to_csv(DIR_C / f"curva_aprendizaje_{v}.csv", index=False)
        co.curva_k(P, df, v, CLASES[v]).to_csv(DIR_C / f"curva_k_{v}.csv", index=False)
        log.info("curvas %s (%.0f s)", v, time.time() - t0)

        m = joblib.load(DIR_A / f"modelo_final_{v}.joblib")
        valores, Z, cols = co.shap_modelo_final(m, df)
        np.savez_compressed(DIR_C / f"shap_{v}.npz", valores=valores.values, Z=Z.to_numpy(), columnas=np.array(cols))
        log.info("SHAP %s listo", v)


# ---------------------------------------------------------------------------
# 4. Tablas y figuras
# ---------------------------------------------------------------------------
def paso_reportes():
    import reportes

    t0 = time.time()
    reportes.generar_todo()
    log.info("Tablas en %s y figuras en %s (%.0f s)", config.TAB_DIR, config.FIG_DIR, time.time() - t0)


def main():
    ensure_dirs()
    t0 = time.time()
    if "--rapido" not in sys.argv:
        paso_datos()
        paso_anidada()
        if "--sin-complementos" not in sys.argv:
            paso_complementos()
    paso_reportes()
    log.info("Listo en %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
