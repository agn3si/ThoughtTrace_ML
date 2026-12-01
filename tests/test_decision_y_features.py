"""Reglas de decisión y expresiones regulares de las features."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from decision import (_f1, ajustar_desplazamientos, jerarquica_suave, predecir_argmax, predecir_desplazado,
                      umbral_f1_macro)
from evaluacion import f1_macro_pred
from features import cobertura, features_peticion, features_respuesta, frac_no_latina, informalidad


def _datos_desbalanceados(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    prior = np.array([0.72, 0.12, 0.06, 0.06, 0.04])
    y = rng.choice(5, n, p=prior)
    logits = rng.normal(0, 1, (n, 5)) + np.log(prior)
    logits[np.arange(n), y] += 0.8                        # señal débil
    P = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, P


def test_f1_rapido_igual_a_sklearn():
    y, P = _datos_desbalanceados()
    pred = P.argmax(axis=1)
    ref = f1_score(y, pred, average="macro", labels=range(5), zero_division=0)
    assert np.isclose(_f1(y, pred, 5), ref)
    assert np.isclose(f1_macro_pred(y, pred, None, 5), ref)


def test_desplazamientos_corrigen_el_colapso_a_la_mayoritaria():
    y, P = _datos_desbalanceados()
    pa = predecir_argmax(P)
    b, f = ajustar_desplazamientos(y, P)
    pr = predecir_desplazado(P, b)
    assert f >= _f1(y, pa, 5)
    assert (pa == 0).mean() > (pr == 0).mean()            # menos "aprobación" tras la regla
    assert len(np.unique(pr)) == 5                         # todas las clases aparecen


def test_umbral_binario():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.28).astype(int)
    s = y * 0.3 + rng.random(2000)
    u, f = umbral_f1_macro(y, s)
    assert f >= f1_score(y, (s >= 0.5).astype(int), average="macro")


def test_jerarquica_suave_es_distribucion():
    rng = np.random.default_rng(2)
    p = rng.random(100)
    Q = rng.dirichlet(np.ones(4), 100)
    S = jerarquica_suave(p, Q)
    assert S.shape == (100, 5) and np.allclose(S.sum(axis=1), 1)


def test_regex_peticion():
    u = pd.Series(["Hi!", "hello, can you help me plan a trip to Rome with a $500 budget?",
                   "no, that's not what i meant", "Thanks! Make it shorter please", "idk what to get her"])
    f = features_peticion(u)
    assert f.user_es_saludo.tolist() == [1, 0, 0, 0, 0]
    assert f.user_corrige.tolist()[2] == 1 and f.user_corrige.tolist()[0] == 0
    assert f.user_agradece.tolist()[3] == 1
    assert f.user_pide_brevedad.tolist()[3] == 1
    assert f.user_n_restricciones.iloc[1] >= 2
    assert informalidad("idk what to get her") > informalidad("Could you help me, please?")


def test_regex_respuesta():
    r = pd.Series(["Great question! 😊 Here are ideas:\n- one\n- two\n\nWould you like more?",
                   "As of my last update, I don't have real-time data.", "你好，我可以帮你。"])
    u = pd.Series(["gift ideas", "who won yesterday?", "hello"])
    f = features_respuesta(r, u, pd.Series([np.nan, "x", "y"]))
    assert f.resp_adulacion_inicio.iloc[0] == 1 and f.resp_cierra_con_oferta.iloc[0] == 1
    assert f.resp_dens_emojis.iloc[0] > 0 and f.resp_n_items_log.iloc[0] > 0
    assert f.resp_desactualizada.iloc[1] == 1
    assert f.resp_otro_alfabeto.iloc[2] > 0.9 and frac_no_latina("hello") == 0
    assert np.isnan(f.rel_log_ratio_resp_prev.iloc[0])
    assert cobertura("trip to Rome for $500", "In Rome, with 500 dollars…") == 1.0
    assert np.isnan(cobertura("help me", "sure"))
