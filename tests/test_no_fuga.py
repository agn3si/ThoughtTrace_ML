"""Pruebas de no fuga: temporal (historial), de partición y de los transformadores por fold."""
import numpy as np
import pandas as pd
import pytest
from datos import primary_reaction
from features import CATALOGO, EMB_TEMA, HIST_CRUDAS, PROHIBIDAS
from transformadores import HistorialSuavizado, LargoVsModelo, TasaInsatModelo, TemaTarea


def _eventos(T):
    th = T["thoughts"]
    r = th[th.kind == "reaction"].sort_values("timestamp")
    g = r.groupby(["conv_id", "turn"]).agg(user_id=("user_id", "first"), ts=("timestamp", "min"),
                                           labels=("label", list)).reset_index()
    g["lab"] = g.labels.map(primary_reaction)
    g["neg"] = (g.lab != "explicit_affirmation").astype(int)
    return g


# ---------------------------------------------------------------------------
# Historial: solo reacciones registradas antes de la respuesta actual
# ---------------------------------------------------------------------------
def test_historial_usuario_solo_previas(tabla, tablas_raw):
    ev = _eventos(tablas_raw)
    for r in tabla.sample(400, random_state=0).itertuples():
        e = ev[(ev.user_id == r.user_id) & (ev.ts < r.asst_ts) & ~((ev.conv_id == r.conv_id) & (ev.turn == r.turn))]
        assert len(e) == r.h_u_k
        assert e.neg.sum() == r.h_u_neg
        for c in ["content_relevance", "presentation_style", "scope_fit", "partial_satisfaction"]:
            assert (e.lab == c).sum() == getattr(r, f"h_u_cnt_{c}")


def test_reaccion_propia_nunca_cuenta(tabla, tablas_raw):
    ev = _eventos(tablas_raw).set_index(["conv_id", "turn"])
    # la reacción a la respuesta actual siempre se registra después de la respuesta
    ts = ev.loc[list(zip(tabla.conv_id, tabla.turn)), "ts"].to_numpy()
    assert (ts > tabla.asst_ts.to_numpy()).all()


def test_historial_conversacion_y_reaccion_previa(tabla, tablas_raw):
    ev = _eventos(tablas_raw)
    assert (tabla.loc[tabla.turn == 1, "conv_prev_reaction"] == "primer_turno").all()
    assert (tabla.loc[tabla.turn == 1, "h_conv_k"] == 0).all()
    for r in tabla[tabla.turn > 1].sample(400, random_state=1).itertuples():
        e = ev[(ev.conv_id == r.conv_id) & (ev.turn < r.turn) & (ev.ts < r.asst_ts)]
        assert len(e) == r.h_conv_k
        ant = ev[(ev.conv_id == r.conv_id) & (ev.turn == r.turn - 1)]
        if len(ant) and ant.ts.iloc[0] < r.asst_ts:
            assert r.conv_prev_reaction == ant.lab.iloc[0]
        else:  # no existe o se anotó DESPUÉS de la respuesta actual → no se usa
            assert r.conv_prev_reaction == "sin_anotacion"


def test_hay_reacciones_previas_anotadas_tarde_y_se_excluyen(tabla, tablas_raw):
    """Casos reales donde la reacción al turno anterior se anotó después de la respuesta actual."""
    ev = _eventos(tablas_raw).set_index(["conv_id", "turn"])
    t = tabla[tabla.turn > 1]
    claves = list(zip(t.conv_id, t.turn - 1))
    ts_prev = ev.ts.reindex(claves).to_numpy()
    tarde = pd.notna(ts_prev) & (ts_prev >= t.asst_ts.to_numpy())
    assert tarde.sum() > 0
    assert (t.conv_prev_reaction[tarde] == "sin_anotacion").all()


# ---------------------------------------------------------------------------
# CV anidada: folds externos e internos, selección solo con entrenamiento
# ---------------------------------------------------------------------------
def test_folds_externos_disjuntos(tabla):
    import anidada as an
    f = an.folds_externos(tabla)
    assert f.notna().all() and set(f.unique()) == {0, 1, 2, 3, 4}
    assert (pd.DataFrame({"u": tabla.user_id, "f": f}).groupby("u").f.nunique() == 1).all()


def test_folds_internos_solo_entrenamiento(tabla):
    import anidada as an
    f = an.folds_externos(tabla)
    tr = tabla[f != 0].reset_index(drop=True)
    fi = an.folds_internos(tr, 3, 0)
    assert set(np.unique(fi)) == {0, 1, 2}
    assert (pd.DataFrame({"u": tr.user_id, "f": fi}).groupby("u").f.nunique() == 1).all()
    assert not set(tr.user_id) & set(tabla[f == 0].user_id)


def test_procedimiento_rechaza_usuarios_compartidos(tabla):
    import anidada as an
    tr = tabla.iloc[:50]
    with pytest.raises(AssertionError):
        an.procedimiento(tr, tr.iloc[:5], {"anidada": {"folds_internos": 3}}, None, None, 0)


def test_seleccion_no_ve_la_prueba_externa(tabla, monkeypatch):
    """`procedimiento` debe llamar a la selección SOLO con filas de entrenamiento externo."""
    import anidada as an
    vistos = []

    def falsa(df_tr, candidatas, cfg, seed=0):
        vistos.append(set(df_tr.user_id))
        raise RuntimeError("alto")
    monkeypatch.setattr(an, "seleccionar", falsa)
    f = an.folds_externos(tabla)
    tr, te = tabla[f != 1], tabla[f == 1]
    from experimento import Cronometro
    with pytest.raises(RuntimeError):
        an.procedimiento(tr, te, {"anidada": {"folds_internos": 3}, "seleccion": {}}, Cronometro(), Cronometro(), 1)
    assert vistos and not vistos[0] & set(te.user_id)


def test_usuario_nuevo_sin_historial():
    import anidada as an
    fs = an.sin_historial(CATALOGO.feature.tolist())
    grupo = dict(zip(CATALOGO.feature, CATALOGO.grupo))
    assert fs and not any(grupo[f] in ("H", "I") for f in fs)


def test_decisiones_por_fold_validas():
    import json
    from config import RESULTS_DIR
    ruta = RESULTS_DIR / "anidada" / "decisiones.json"
    if not ruta.exists():
        pytest.skip("Falta results/anidada/decisiones.json")
    d = json.loads(ruta.read_text(encoding="utf-8"))
    cat = set(CATALOGO.feature)
    for k, v in d.items():
        assert set(v["features"]) <= cat and not set(v["features"]) & PROHIBIDAS
        assert 30 <= len(v["features"]) <= 50


def test_texto_vectorizado_solo_como_bloque():
    """El texto vectorizado (TF-IDF → SVD) solo entra como el bloque T, nunca como columnas sueltas ni en la selección."""
    import anidada as an
    assert not any(f.startswith(("tfidf", "svd", "emb")) for f in CATALOGO.feature)
    assert CATALOGO[CATALOGO.grupo == "T"].feature.tolist() == ["texto_svd"]
    assert "texto_svd" not in an.CANDIDATAS


def test_texto_svd_vocabulario_solo_con_entrenamiento(tabla):
    """El vocabulario TF-IDF y la SVD se aprenden solo con el fold de entrenamiento."""
    from transformadores import TextoSVD
    tr = _train(tabla)
    a, b = tr[tr.fold != 0], tr[tr.fold == 0].copy()
    t = TextoSVD("user_text", 10).fit(a[["user_text"]])
    z1 = t.transform(b[["user_text"]])
    b["user_text"] = b.user_text + " palabranuevaxyz palabranuevaxyz"
    assert "palabranuevaxyz" not in t.tfidf_.vocabulary_
    assert np.allclose(z1, t.transform(b[["user_text"]]))       # una palabra que no vio no cambia nada


# ---------------------------------------------------------------------------
# Transformadores ajustados solo con el fold de entrenamiento
# ---------------------------------------------------------------------------
def _train(tabla):
    return tabla[tabla.split == "train"].reset_index(drop=True)


def test_historial_suavizado_prior_del_fold(tabla):
    tr = _train(tabla)
    p = []
    for k in range(5):
        h = HistorialSuavizado().fit(tr.loc[tr.fold != k, HIST_CRUDAS])
        p.append(h.p0_["u_tasa_neg_suav"])
    assert len(set(np.round(p, 6))) == 5          # cada fold tiene su propio prior
    # con k = 0 la tasa suavizada es el prior (valor neutral), no 0
    h = HistorialSuavizado().fit(tr[HIST_CRUDAS])
    z = h.transform(tr.loc[tr.h_u_k == 0, HIST_CRUDAS])[:, 0]
    assert np.allclose(z, h.p0_["u_tasa_neg_suav"])


def test_tasa_modelo_no_lee_y_de_validacion(tabla):
    tr = _train(tabla)
    cols = ["model_name", "user_id", "y_bin"]
    a, b = tr[tr.fold != 0], tr[tr.fold == 0].copy()
    t = TasaInsatModelo().fit(a[cols])
    v1 = t.transform(b[cols])
    b["y_bin"] = 1 - b.y_bin                      # cambiar las etiquetas de validación no cambia nada
    assert np.allclose(v1, t.transform(b[cols]))


def test_tasa_modelo_cross_fitting_excluye_al_propio_usuario(tabla):
    tr = _train(tabla)
    cols = ["model_name", "user_id", "y_bin"]
    X = tr[cols].copy()
    v1 = TasaInsatModelo().fit_transform(X)[:, 0]
    u = X.user_id.iloc[0]
    X2 = X.copy()
    X2.loc[X2.user_id == u, "y_bin"] = 1 - X2.loc[X2.user_id == u, "y_bin"]
    v2 = TasaInsatModelo().fit_transform(X2)[:, 0]
    mask = (X.user_id == u).to_numpy()
    assert np.allclose(v1[mask], v2[mask])         # su propio valor no depende de sus etiquetas


def test_interacciones_prior_del_fold(tabla):
    from transformadores import IX_ENTRADAS, Interacciones
    tr = _train(tabla)
    a = Interacciones().fit(tr.loc[tr.fold != 0, IX_ENTRADAS])
    b = Interacciones().fit(tr.loc[tr.fold != 1, IX_ENTRADAS])
    assert a.hist_.p0_ != b.hist_.p0_
    assert not np.allclose(a.media_, b.media_)          # medias de centrado propias de cada fold
    z = a.transform(tr.loc[tr.fold == 0, IX_ENTRADAS])
    assert z.shape[1] == 3 and np.isfinite(z).all()


def test_interacciones_centradas_no_redundantes(tabla):
    """El producto de factores centrados no debe quedar ordenado como su efecto principal."""
    from transformadores import IX_ENTRADAS, HistorialSuavizado, Interacciones
    from features import HIST_CRUDAS
    tr = _train(tabla)
    ix = Interacciones().fit(tr[IX_ENTRADAS])
    z = pd.DataFrame(ix.transform(tr[IX_ENTRADAS]), columns=Interacciones.SALIDAS)
    h = pd.DataFrame(HistorialSuavizado().fit(tr[HIST_CRUDAS]).transform(tr[HIST_CRUDAS]), columns=HistorialSuavizado.SALIDAS)
    for s, (a, _) in Interacciones._PARES.items():
        assert abs(z[s].corr(h[a], method="spearman")) < 0.85


def test_largo_vs_modelo_y_tema_solo_con_entrenamiento(tabla):
    tr = _train(tabla)
    a, b = tr[tr.fold != 0], tr[tr.fold == 0]
    lm = LargoVsModelo().fit(a[["model_name", "resp_log_palabras"]])
    m_a = a.groupby("model_name").resp_log_palabras.mean()
    assert np.allclose(lm.stats_["mean"].sort_index(), m_a.sort_index())
    tt = TemaTarea(k=10).fit(a[EMB_TEMA])
    oh = tt.transform(b[EMB_TEMA])
    assert oh.shape == (len(b), 10) and np.allclose(oh.sum(axis=1), 1)


# ---------------------------------------------------------------------------
# Código nuevo de esta carpeta
# ---------------------------------------------------------------------------
def test_particion_80_20_sin_usuarios_compartidos(tabla):
    from datos import particion_usuarios
    s = particion_usuarios(tabla)
    assert (pd.DataFrame({"u": tabla.user_id, "s": s}).groupby("u").s.nunique() == 1).all()
    assert (s == tabla.split.to_numpy()).all()             # la misma partición guardada en la tabla


def test_procedimiento_fijo_no_lee_etiquetas_de_prueba(tabla):
    """En `complementos.un_fold`, cambiar las etiquetas de la prueba externa no cambia sus predicciones."""
    import anidada as an
    from complementos import un_fold
    f = an.folds_externos(tabla)
    tr, te = tabla[f != 0], tabla[f == 0].copy()
    feats = ["u_tasa_neg_suav", "conv_prev_reaction", "log_turn", "resp_log_palabras", "tasa_insat_modelo_te"]
    params = {"C": 0.01, "class_weight": "balanced"}
    S1, p1 = un_fold(tr, te, "binaria", feats, "LogisticRegression", params, 0)
    te["y_bin"] = 1 - te.y_bin
    te["y5"] = np.where(te.y_bin == 1, "content_relevance", "explicit_affirmation")
    S2, p2 = un_fold(tr, te, "binaria", feats, "LogisticRegression", params, 0)
    assert np.allclose(S1, S2) and (p1 == p2).all()


def test_predicciones_de_entrenamiento_sin_usuarios_de_prueba():
    from config import RESULTS_DIR
    ruta = RESULTS_DIR / "anidada" / "predicciones_entrenamiento.parquet"
    if not ruta.exists():
        pytest.skip("Falta results/anidada/predicciones_entrenamiento.parquet")
    PE = pd.read_parquet(ruta)
    P = pd.read_parquet(RESULTS_DIR / "anidada" / "predicciones.parquet")
    for k in range(5):
        en_prueba = set(P[P.fold_externo == k].user_id)
        assert not set(PE[PE.fold_externo == k].user_id) & en_prueba
