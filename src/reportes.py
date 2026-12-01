"""Tablas (reports/tablas) y figuras (reports/figuras) a partir de lo guardado en results/ y de la
tabla de features. No ajusta ningún modelo.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, TAB_DIR, TABLA_FEATURES
from datos import CORTO, REACTION_LABELS
from features import CATALOGO, GRUPOS
from figuras import COLOR_BIN, COLOR_CLASE, PALETA, TEXTO, TEXTO_2, barras_ic, estilo, guardar, matriz_confusion
from resumen import CLASES, diferencia_f1, metricas, metricas_curso, puntajes, sub

DIR_A = RESULTS_DIR / "anidada"
DIR_C = RESULTS_DIR / "complementos"
NOMBRE = {"binaria": "Binaria", "cinco_clases": "Directa 5 clases", "jerarquica": "Jerárquica"}
GRUPO = dict(zip(CATALOGO.feature, CATALOGO.grupo))


def tabla(df: pd.DataFrame, nombre: str):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / f"{nombre}.csv", index=False)


def _cerrar(fig, nombre):
    guardar(fig, nombre)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 01 · EDA
# ---------------------------------------------------------------------------
def _wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    medio = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centro - medio, centro + medio


def _tasa_por(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Tasa de insatisfacción por categoría con IC 95% de Wilson."""
    g = d.groupby(col, observed=True).y_bin.agg(["sum", "size"]).rename(columns={"sum": "insatisfechas", "size": "n"})
    g["tasa_insatisfaccion"] = g.insatisfechas / g.n
    g["ic_inf"], g["ic_sup"] = _wilson(g.insatisfechas, g.n)
    return g


def _pastel(ax, valores, etiquetas, colores, titulo, leyenda=False):
    """Gráfica de pastel; con `leyenda=True` los nombres van en una leyenda (para rebanadas chicas)."""
    ax.pie(valores, labels=None if leyenda else etiquetas, colors=colores, autopct="%1.1f%%", startangle=90,
           counterclock=False, pctdistance=0.78 if leyenda else 0.6,
           wedgeprops={"edgecolor": "white", "linewidth": 1.5}, textprops={"fontsize": 8.5})
    if leyenda:
        ax.legend(etiquetas, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False)
    ax.set_title(titulo)
    ax.axis("equal")


def eda(df: pd.DataFrame, T: dict):
    conv, msg, th = T["conversations"], T["messages"], T["thoughts"]
    gris = "#b8b7b0"

    # 1. tamaño y cobertura (pasteles)
    asis = msg[msg.type == "assistant"]
    con_reac = asis.set_index(["conv_id", "msg_idx"]).index.isin(th[th.kind == "reaction"].set_index(["conv_id", "msg_idx"]).index)
    usr = msg[msg.type == "user"]
    con_motivo = usr.set_index(["conv_id", "msg_idx"]).index.isin(th[th.kind == "reason"].set_index(["conv_id", "msg_idx"]).index)
    cob = pd.DataFrame({"grupo": ["respuestas del asistente", "respuestas del asistente", "mensajes del usuario",
                                  "mensajes del usuario", "pensamientos", "pensamientos", "respuestas anotadas", "respuestas anotadas"],
                        "categoria": ["con reacción", "sin reacción", "con motivo", "sin motivo", "reacciones", "motivos",
                                      "una reacción", "más de una reacción"],
                        "n": [int(con_reac.sum()), int((~con_reac).sum()), int(con_motivo.sum()), int((~con_motivo).sum()),
                              int((th.kind == "reaction").sum()), int((th.kind == "reason").sum()),
                              int((df.n_reacciones_resp == 1).sum()), int((df.n_reacciones_resp > 1).sum())]})
    tabla(cob, "eda_cobertura")
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (g, s) in zip(axs, cob.groupby("grupo", sort=False)):
        _pastel(ax, s.n, s.categoria, [PALETA[0], gris], g.capitalize())
    fig.tight_layout()
    _cerrar(fig, "eda_cobertura")

    # 2. usuarios, conversaciones y turnos
    turnos = usr.groupby("conv_id").turn.max()
    por_usuario = conv.groupby("user_id").size()
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    v = por_usuario.value_counts().sort_index()
    axs[0].bar(v.index.astype(str), v.values, color=PALETA[0], width=0.7)
    axs[0].set_title("Conversaciones por usuario")
    axs[0].set_xlabel("conversaciones")
    axs[0].set_ylabel("usuarios")
    v = turnos.clip(upper=15).value_counts().sort_index()
    axs[1].bar(v.index, v.values, color=PALETA[0], width=0.7)
    axs[1].set_title("Turnos por conversación (15 = 15 o más)")
    axs[1].set_xlabel("turnos")
    axs[1].set_ylabel("conversaciones")
    m = conv.groupby("user_id").model_name.nunique().value_counts()
    _pastel(axs[2], m.values, [f"{i} modelo(s) por usuario" for i in m.index], [PALETA[0], PALETA[3], gris][:len(m)],
            "¿Con cuántos LLM habló cada usuario?")
    fig.tight_layout()
    _cerrar(fig, "eda_usuarios_turnos")

    # 3. conversaciones por modelo de lenguaje
    orden = conv.model_name.value_counts()
    prov = conv.drop_duplicates("model_name").set_index("model_name").model_provider
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(range(len(orden)), orden.values[::-1], color=PALETA[0], height=0.65)
    ax.set_yticks(range(len(orden)), [f"{m}  ({prov[m]})" for m in orden.index[::-1]], fontsize=8)
    ax.set_xlabel("conversaciones")
    ax.set_title("Conversaciones por modelo de lenguaje")
    fig.tight_layout()
    _cerrar(fig, "eda_conversaciones_por_modelo")

    # 4. etiquetas de todos los pensamientos (reacciones y motivos)
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, tipo, titulo in ((axs[0], "reaction", "Reacciones (5 clases)"), (axs[1], "reason", "Motivos (7 clases)")):
        vc = th[th.kind == tipo].label.value_counts(normalize=True).sort_values()
        ax.barh([CORTO.get(c, c) for c in vc.index], vc.values, color=PALETA[0], height=0.6)
        for i, x in enumerate(vc.values):
            ax.text(x + 0.005, i, f"{x:.1%}", va="center", fontsize=8)
        ax.set_xlabel("proporción de pensamientos")
        ax.set_title(titulo)
    fig.tight_layout()
    _cerrar(fig, "eda_etiquetas_pensamientos")

    # 5. distribución de la etiqueta (barras + pasteles de 5 clases, binaria y tipo de queja)
    t = df.y5.value_counts().reindex(REACTION_LABELS).rename("n").to_frame()
    t["porcentaje"] = 100 * t.n / t.n.sum()
    tabla(t.rename_axis("reaccion").reset_index(), "eda_distribucion_etiqueta")
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2), gridspec_kw={"width_ratios": [1.4, 1, 1, 1]})
    axs[0].barh(range(5), t.porcentaje / 100, color=[COLOR_CLASE[c] for c in REACTION_LABELS], height=0.6)
    axs[0].set_yticks(range(5), [CORTO[c] for c in REACTION_LABELS])
    axs[0].invert_yaxis()
    for i, x in enumerate(t.porcentaje / 100):
        axs[0].text(x + 0.01, i, f"{x:.1%}", va="center", fontsize=9)
    axs[0].set_xlabel("proporción de respuestas anotadas")
    axs[0].set_title("Reacción principal (5 clases)")
    _pastel(axs[1], t.n, [CORTO[c] for c in REACTION_LABELS], [COLOR_CLASE[c] for c in REACTION_LABELS], "5 clases",
            leyenda=True)
    b = df.y_bin.value_counts().reindex([0, 1])
    _pastel(axs[2], b.values, ["satisfecho", "insatisfecho"], [COLOR_BIN["satisfecho"], COLOR_BIN["insatisfecho"]], "Binaria")
    q = t.loc[REACTION_LABELS[1:]]
    _pastel(axs[3], q.n, [CORTO[c] for c in q.index], [COLOR_CLASE[c] for c in q.index], "Tipo de queja (solo insatisfechas)")
    fig.tight_layout()
    _cerrar(fig, "eda_distribucion_etiqueta")

    # 6. tipos de variables del catálogo
    tipos = CATALOGO.tipo.map({"num": "numérica", "bin": "binaria", "cat": "categórica", "esp": "ajustada en el fold"})
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    v = tipos.value_counts()
    _pastel(axs[0], v.values, v.index, PALETA[:len(v)], f"Tipo de las {len(CATALOGO)} entradas del catálogo")
    ct = pd.crosstab(CATALOGO.grupo.map(lambda g: f"{g} · {GRUPOS[g]}"), tipos)
    izq = np.zeros(len(ct))
    for j, c in enumerate(v.index):
        if c in ct:
            axs[1].barh(range(len(ct)), ct[c], left=izq, color=PALETA[j], label=c, height=0.6)
            izq += ct[c].to_numpy()
    axs[1].set_yticks(range(len(ct)), ct.index, fontsize=8)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("número de features")
    axs[1].set_title("Features por grupo y tipo")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    _cerrar(fig, "eda_tipos_variables")

    # 7. faltantes y atípicos en las features numéricas
    numericas = [f for f in CATALOGO[CATALOGO.tipo.isin(["num", "bin"])].feature if f in df.columns]
    falt = df[numericas].isna().mean().mul(100)
    q1, q3 = df[numericas].quantile(0.25), df[numericas].quantile(0.75)
    riq = q3 - q1
    fuera = ((df[numericas] < q1 - 3 * riq) | (df[numericas] > q3 + 3 * riq)).mean().mul(100)
    fuera[riq == 0] = 0.0
    tabla(pd.DataFrame({"feature": numericas, "faltantes_%": falt.values, "fuera_3_RIQ_%": fuera.values}), "eda_faltantes_atipicos")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    f = falt[falt > 0].sort_values()
    axs[0].barh(f.index, f.values, color=PALETA[1], height=0.6)
    for i, x in enumerate(f.values):
        axs[0].text(x + 0.3, i, f"{x:.1f}%", va="center", fontsize=8)
    axs[0].set_xlabel("% de filas con faltante")
    axs[0].set_title(f"Faltantes: {len(f)} de {len(numericas)} features numéricas")
    axs[0].tick_params(axis="y", labelsize=8)
    a = fuera[fuera > 1].sort_values()
    axs[1].barh(a.index, a.values, color=PALETA[3], height=0.6)
    axs[1].set_xlabel("% de filas fuera de 3 rangos intercuartílicos")
    axs[1].set_title("Valores atípicos (features con más de 1%)")
    axs[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    _cerrar(fig, "eda_faltantes_atipicos")

    # 8. ¿cuándo se anotan las reacciones? (antes o después del siguiente mensaje del usuario)
    r = th[th.kind == "reaction"].groupby(["conv_id", "turn"]).timestamp.min()
    u = usr.set_index(["conv_id", "turn"]).timestamp
    sig = u.groupby(level=0).shift(-1)
    tiempos = pd.concat([r.rename("reaccion"), sig.rename("siguiente")], axis=1).dropna()
    tarde = int((tiempos.reaccion > tiempos.siguiente).sum())
    k_prev = df.h_u_k.eq(0).map({True: "sin reacciones previas (k = 0)", False: "con reacciones previas (k ≥ 1)"}).value_counts()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    _pastel(axs[0], [len(tiempos) - tarde, tarde], ["antes del siguiente\nmensaje", "después del siguiente\nmensaje"],
            [PALETA[0], PALETA[1]], "¿Cuándo se anotó la reacción?")
    _pastel(axs[1], k_prev.values, k_prev.index, [gris, PALETA[0]], "Respuestas según el historial del usuario")
    fig.tight_layout()
    _cerrar(fig, "eda_momento_anotacion")

    # 9. quejas según el turno (8 = 8 o más)
    d = df.assign(turno=df.turn.clip(upper=8))
    q = _tasa_por(d, "turno")
    for c in REACTION_LABELS[1:]:
        q[f"prop_{c}"] = d.groupby("turno").y5.apply(lambda s, c=c: (s == c).mean())
    tabla(q.reset_index(), "eda_quejas_por_turno")
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
    ax = axs[0]
    ax.plot(q.index, q.tasa_insatisfaccion, "o-", color=PALETA[1])
    ax.fill_between(q.index, q.ic_inf, q.ic_sup, color=PALETA[1], alpha=0.15)
    for x, (n, y) in zip(q.index, zip(q.n, q.ic_sup)):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7, color=TEXTO_2)
    ax.set_xlabel("turno (8 = 8 o más)")
    ax.set_ylabel("proporción insatisfecha")
    ax.set_title("Insatisfacción según el turno (IC 95%)")
    ax = axs[1]
    abajo = np.zeros(len(q))
    for c in REACTION_LABELS[1:]:
        ax.bar(q.index, q[f"prop_{c}"], bottom=abajo, color=COLOR_CLASE[c], label=CORTO[c], width=0.7, edgecolor="white")
        abajo += q[f"prop_{c}"].to_numpy()
    ax.set_xlabel("turno (8 = 8 o más)")
    ax.set_ylabel("proporción de todas las respuestas")
    ax.set_title("Composición de las quejas según el turno")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    _cerrar(fig, "eda_quejas_por_turno")

    # 10. modelo de lenguaje: tasa de insatisfacción y tipo de queja
    g = _tasa_por(df, "model_name").sort_values("tasa_insatisfaccion")
    tabla(g.reset_index(), "eda_insatisfaccion_por_modelo")
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1, 1.2]})
    y = np.arange(len(g))
    axs[0].hlines(y, g.ic_inf, g.ic_sup, color=gris, lw=2)
    axs[0].plot(g.tasa_insatisfaccion, y, "o", color=PALETA[1])
    axs[0].axvline(df.y_bin.mean(), color=TEXTO_2, ls="--", lw=1)
    axs[0].set_yticks(y, [f"{m} (n={n})" for m, n in zip(g.index, g.n)], fontsize=8)
    axs[0].set_xlabel("proporción insatisfecha (IC 95%)")
    axs[0].set_title("Insatisfacción por modelo de lenguaje")
    ins = df[df.y_bin == 1]
    ct = pd.crosstab(ins.model_name, ins.y5, normalize="index").reindex(index=g.index, columns=REACTION_LABELS[1:])
    izq = np.zeros(len(ct))
    for c in REACTION_LABELS[1:]:
        axs[1].barh(y, ct[c], left=izq, color=COLOR_CLASE[c], label=CORTO[c], height=0.7, edgecolor="white")
        izq += ct[c].to_numpy()
    axs[1].set_yticks(y, g.index, fontsize=8)
    axs[1].set_xlabel("proporción entre las insatisfechas")
    axs[1].set_title("Tipo de queja según el modelo")
    axs[1].legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    _cerrar(fig, "eda_modelo_de_lenguaje")

    # 11. reacción actual según la reacción del turno anterior
    orden = ["primer_turno", "sin_anotacion"] + REACTION_LABELS
    ct = pd.crosstab(df.conv_prev_reaction, df.y5, normalize="index").reindex(index=orden, columns=REACTION_LABELS)
    n_prev = df.conv_prev_reaction.value_counts().reindex(orden)
    tabla(ct.assign(n=n_prev).rename_axis("reaccion_previa").reset_index(), "eda_reaccion_previa")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.imshow(ct, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, f"{ct.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if ct.iloc[i, j] > 0.55 else TEXTO)
    ax.set_xticks(range(5), [CORTO[c] for c in REACTION_LABELS], rotation=20, ha="right")
    ax.set_yticks(range(len(orden)), [f"{CORTO.get(c, c)} (n={n})" for c, n in n_prev.items()], fontsize=8)
    ax.set_xlabel("reacción actual")
    ax.set_ylabel("reacción al turno anterior")
    ax.set_title("Reacción actual según la del turno anterior (proporción por fila)")
    ax.grid(False)
    fig.tight_layout()
    _cerrar(fig, "eda_reaccion_previa")

    # 12. historial del usuario
    d = df.assign(k_tramo=pd.cut(df.h_u_k, [-1, 0, 1, 2, 4, 9, 10_000], labels=["0", "1", "2", "3–4", "5–9", "10+"]))
    tk = _tasa_por(d, "k_tramo")
    con = df[df.h_u_k > 0].assign(tasa_prev=lambda x: pd.cut(x.h_u_neg / x.h_u_k, [-0.01, 0, 0.25, 0.5, 0.75, 1.0],
                                                              labels=["0", "(0, .25]", "(.25, .5]", "(.5, .75]", "(.75, 1]"]))
    tp = _tasa_por(con, "tasa_prev")
    usu = df.groupby("user_id").y_bin.agg(["mean", "size"])
    usu = usu[usu["size"] >= 3]
    tabla(pd.concat([tk.reset_index().assign(tabla="k"), tp.reset_index().assign(tabla="tasa_previa")]), "eda_historial_usuario")
    fig, axs = plt.subplots(1, 3, figsize=(17, 3.8))
    for ax, t_, titulo, xl in ((axs[0], tk, "Insatisfacción según k (reacciones previas del usuario)", "k"),
                               (axs[1], tp, "Según la tasa de quejas previa del usuario (k ≥ 1)", "tasa de quejas previa")):
        x = np.arange(len(t_))
        ax.bar(x, t_.tasa_insatisfaccion, color=PALETA[1], width=0.6)
        ax.errorbar(x, t_.tasa_insatisfaccion, yerr=[t_.tasa_insatisfaccion - t_.ic_inf, t_.ic_sup - t_.tasa_insatisfaccion],
                    fmt="none", ecolor=TEXTO, capsize=3)
        ax.set_xticks(x, [f"{i}\n(n={n})" for i, n in zip(t_.index, t_.n)], fontsize=7)
        ax.set_xlabel(xl)
        ax.set_ylabel("proporción insatisfecha")
        ax.set_title(titulo)
    axs[2].hist(usu["mean"], bins=20, color=PALETA[0])
    axs[2].axvline(df.y_bin.mean(), color=TEXTO_2, ls="--", lw=1)
    axs[2].set_xlabel("tasa de quejas del usuario")
    axs[2].set_ylabel("usuarios")
    axs[2].set_title(f"Tasa de quejas por usuario ({len(usu)} usuarios con ≥ 3 reacciones)")
    fig.tight_layout()
    _cerrar(fig, "eda_historial_usuario")
    p = df.y_bin.mean()
    tabla(pd.DataFrame([{"usuarios_con_3_o_mas": len(usu), "varianza_observada": usu["mean"].var(),
                         "varianza_esperada_binomial": (p * (1 - p) / usu["size"]).mean(),
                         "pct_nunca_se_quejo": 100 * (usu["mean"] == 0).mean()}]), "eda_heterogeneidad_usuarios")

    # 13. longitud de la respuesta y del mensaje según la reacción
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, col, titulo in ((axs[0], "resp_log_palabras", "Longitud de la respuesta"),
                            (axs[1], "user_log_palabras", "Longitud del mensaje del usuario")):
        datos = [df.loc[df.y5 == c, col].dropna() for c in REACTION_LABELS]
        caja = ax.boxplot(datos, vert=False, patch_artist=True, widths=0.55, flierprops={"markersize": 1.5})
        for parche, c in zip(caja["boxes"], REACTION_LABELS):
            parche.set_facecolor(COLOR_CLASE[c])
        ax.set_yticks(range(1, 6), [CORTO[c] for c in REACTION_LABELS])
        ax.invert_yaxis()
        ax.set_xlabel(f"{col} = log(1 + palabras)")
        ax.set_title(f"{titulo} según la reacción")
    fig.tight_layout()
    _cerrar(fig, "eda_longitud")

    # 14. correlación de Spearman de cada feature numérica con la insatisfacción
    rho = df[numericas].corrwith(df.y_bin, method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 8))
    ax.barh(rho.index, rho.values, color=[PALETA[1] if v > 0 else PALETA[0] for v in rho.values], height=0.65)
    ax.axvline(0, color=TEXTO_2, lw=0.8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("ρ de Spearman con la insatisfacción")
    ax.set_title("Correlación de cada feature numérica con la insatisfacción")
    fig.tight_layout()
    _cerrar(fig, "eda_spearman_insatisfaccion")

    # 15. media de cada feature numérica por clase (estandarizada)
    medias = df.groupby("y5")[numericas].mean().reindex(REACTION_LABELS).T
    z = medias.sub(df[numericas].mean(), axis=0).div(df[numericas].std(), axis=0)
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    ax.set_xticks(range(5), [CORTO[c] for c in REACTION_LABELS], rotation=20, ha="right")
    ax.set_yticks(range(len(z)), z.index, fontsize=7.5)
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.04, label="media de la clase − media global (en DE)")
    ax.set_title("Perfil de cada reacción en las features numéricas")
    fig.tight_layout()
    _cerrar(fig, "eda_perfil_por_clase")

    # 16. correlación entre features numéricas
    R = df[numericas].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(R)), R.columns, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(R)), R.index, fontsize=6.5)
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.04, label="Spearman")
    ax.set_title("Correlación de Spearman entre las features numéricas")
    fig.tight_layout()
    _cerrar(fig, "eda_correlacion")
    pares = R.where(np.triu(np.ones(R.shape, dtype=bool), 1)).stack().rename("spearman").reset_index()
    pares.columns = ["feature_a", "feature_b", "spearman"]
    tabla(pares[pares.spearman.abs() > 0.7].sort_values("spearman", key=abs, ascending=False), "eda_pares_correlacionados")


# ---------------------------------------------------------------------------
# 02 · Ingeniería de características (descriptivo, usuarios de entrenamiento de la partición 80/20)
# ---------------------------------------------------------------------------
def ingenieria(df: pd.DataFrame, S: pd.DataFrame, D: dict):
    from fe_analisis import grafica, heatmap_correlacion, materializar, tabla_asociacion

    tabla(CATALOGO, "catalogo_features")
    tr = df[df.split == "train"].reset_index(drop=True)
    sueltas = [f for f in CATALOGO.feature if GRUPO[f] != "T"]   # el bloque de texto no es una columna
    d = materializar(tr, sueltas)
    for f in sueltas:
        grafica(d, f, guardar_como=f"fe_{f}")
        plt.close("all")
    filas = []
    for g in [g for g in GRUPOS if g != "T"]:
        fs = [f for f in CATALOGO.feature if GRUPO[f] == g]
        filas.append(tabla_asociacion(d, fs).reset_index().assign(grupo=g))
        if len(fs) > 1:
            heatmap_correlacion(d, fs, f"Correlación de Spearman — grupo {g}")
            _cerrar(plt.gcf(), f"fe_corr_{g}")
    tabla(pd.concat(filas, ignore_index=True), "fe_asociacion")

    # selección dentro de cada fold externo (y en el ajuste final, fold -1)
    w = S.pivot_table(index="feature", columns="fold_externo", values="elegida", aggfunc="first")
    w.columns = ["final_todos" if c == -1 else f"fold_{c}" for c in w.columns]
    fr = S[S.fold_externo == -1].set_index("feature")[["freq_binaria", "freq_etapa2", "freq_max"]]
    w = w.join(fr).reindex(sueltas)
    w.insert(0, "grupo", w.index.map(GRUPO))
    w["n_folds_elegida"] = w[[c for c in w.columns if c.startswith("fold_")]].fillna(False).astype(bool).sum(axis=1)
    tabla(w.rename_axis("feature").reset_index(), "seleccion_por_fold")
    fig, ax = plt.subplots(figsize=(7, 11))
    m = w[[c for c in w.columns if c.startswith("fold_")] + ["final_todos"]].fillna(False).astype(float)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(m)), [f"{f} ({GRUPO[f]})" for f in m.index], fontsize=7.5)
    ax.grid(False)
    ax.set_title("Features elegidas en cada fold externo")
    fig.tight_layout()
    _cerrar(fig, "seleccion_por_fold")


# ---------------------------------------------------------------------------
# 03 · Modelado y evaluación
# ---------------------------------------------------------------------------
def modelado(P: pd.DataFrame, PE: pd.DataFrame, D: dict, M: pd.DataFrame):
    # modelos candidatos: CV interna de cada fold externo (escenario principal)
    m = M[(M.escenario == "usuario_conocido") & (M.fold_externo >= 0)]
    c = m.groupby(["version", "con_texto", "modelo"]).agg(f1_macro_oof_media=("f1_macro_oof", "mean"),
                                              f1_macro_oof_de=("f1_macro_oof", "std"),
                                              pr_auc_oof_media=("pr_auc_oof", "mean"),
                                              f1_macro_argmax_media=("f1_macro_oof_argmax", "mean")).reset_index()
    tabla(c.sort_values(["version", "f1_macro_oof_media"], ascending=[True, False]), "modelos_candidatos")
    vers = ["binaria", "cinco_clases", "etapa2_tipo_queja"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for ax, v in zip(axs, vers):
        sin = c[(c.version == v) & ~c.con_texto].sort_values("f1_macro_oof_media").set_index("modelo")
        con = c[(c.version == v) & c.con_texto].set_index("modelo").reindex(sin.index)
        y = np.arange(len(sin))
        for t, dy, color, nombre in ((sin, -0.2, PALETA[0], "sin texto"), (con, 0.2, PALETA[1], "con texto (T)")):
            ax.barh(y + dy, t.f1_macro_oof_media, xerr=t.f1_macro_oof_de, color=color, height=0.38, label=nombre,
                    error_kw={"ecolor": TEXTO_2, "lw": 1, "capsize": 2})
        ax.set_yticks(y, sin.index, fontsize=8)
        ax.set_xlabel("F1 macro OOF interno (media ± DE de 5 folds)")
        ax.set_title({"etapa2_tipo_queja": "Etapa 2 (tipo de queja)"}.get(v, NOMBRE.get(v)))
        lo = c[c.version == v].f1_macro_oof_media.min() - 0.05
        ax.set_xlim(max(0, lo), None)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    _cerrar(fig, "modelos_candidatos")

    # modelo, hiperparámetros y regla elegidos en cada fold externo
    filas = []
    for k, d in D.items():
        for v in d["finales"]:
            filas.append({"fold_externo": k, "version": v, "modelo": d["finales"][v], "params": json.dumps(d["params"][v]),
                          "regla": d["reglas"][v]["tipo"],
                          "umbral_o_desplazamientos": json.dumps(d["reglas"][v].get("umbral", d["reglas"][v].get("b"))),
                          "f1_macro_oof_interno": d["reglas"][v]["f1_macro_oof"],
                          "con_texto": d["texto"][v]["con_texto"], "n_features": len(d["features"])})
        if "jerarquica" in d:
            j = d["jerarquica"]
            filas.append({"fold_externo": k, "version": "jerarquica", "modelo": f"{j['etapa1']} + {j['etapa2']}",
                          "regla": j["regla"]["tipo"], "umbral_o_desplazamientos": json.dumps(j["regla"]["b"]),
                          "f1_macro_oof_interno": j["regla"]["f1_macro_oof"], "n_features": len(d["features"])})
    tabla(pd.DataFrame(filas), "modelos_elegidos_por_fold")

    # decisión del bloque de texto en cada fold externo (CV interna, bootstrap pareado de usuarios)
    tabla(pd.DataFrame([{"fold_externo": k, "version": v, **t} for k, d in D.items() for v, t in d["texto"].items()]),
          "texto_por_fold")

    # métricas del curso: entrenamiento (resustitución en cada fold externo) y prueba (predicciones externas)
    filas = []
    for v in ("binaria", "cinco_clases", "jerarquica"):
        for conjunto, X in (("entrenamiento", PE), ("prueba (CV externa)", P)):
            filas.append({"version": v, "conjunto": conjunto, **metricas_curso(sub(X, v), v)})
    mc = pd.DataFrame(filas)
    tabla(mc, "metricas_entrenamiento_prueba")
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, met in zip(axs, ["f1_macro", "roc_auc", "pr_auc"]):
        for j, (conjunto, color) in enumerate((("entrenamiento", PALETA[6]), ("prueba (CV externa)", PALETA[0]))):
            t = mc[mc.conjunto == conjunto]
            x = np.arange(3) + (j - 0.5) * 0.38
            err = np.vstack([t[met] - t[f"{met}_inf"], t[f"{met}_sup"] - t[met]])
            ax.bar(x, t[met], 0.36, color=color, label=conjunto, yerr=err,
                   error_kw={"ecolor": TEXTO_2, "lw": 1, "capsize": 2})
        ax.set_xticks(range(3), [NOMBRE[v] for v in ("binaria", "cinco_clases", "jerarquica")])
        ax.set_title({"f1_macro": "F1 macro", "roc_auc": "AUC-ROC", "pr_auc": "PR-AUC"}[met])
        ax.set_ylim(0, 1)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    _cerrar(fig, "metricas_entrenamiento_prueba")

    # métricas por clase y variación entre folds (predicciones externas)
    por = [metricas(P, v) for v in ("binaria", "cinco_clases", "jerarquica")]
    tabla(pd.DataFrame(por), "metricas_por_clase_y_fold")

    # regla de decisión: desplazamientos por clase vs. argmax (mismas predicciones externas)
    filas = []
    from evaluacion import bootstrap, bootstrap_diferencia, metrica_f1
    for v in ("binaria", "cinco_clases", "jerarquica"):
        d = sub(P, v)
        K = len(CLASES[v])
        a = bootstrap(metrica_f1(K), d.y, d.pred_regla, d.user_id)
        b = bootstrap(metrica_f1(K), d.y, d.pred_argmax, d.user_id)
        dif = bootstrap_diferencia(metrica_f1(K), d.y, d.pred_regla, d.pred_argmax, d.user_id)
        filas.append({"version": v, "f1_regla": a["valor"], "f1_regla_inf": a["ic_inf"], "f1_regla_sup": a["ic_sup"],
                      "f1_argmax": b["valor"], "f1_argmax_inf": b["ic_inf"], "f1_argmax_sup": b["ic_sup"],
                      "dif": dif["dif"], "dif_inf": dif["ic_inf"], "dif_sup": dif["ic_sup"],
                      "pct_quejas_predichas_aprobacion_regla": _pct_quejas_a_aprobacion(d, "pred_regla", v),
                      "pct_quejas_predichas_aprobacion_argmax": _pct_quejas_a_aprobacion(d, "pred_argmax", v)})
    tabla(pd.DataFrame(filas), "regla_vs_argmax")

    # matrices de confusión normalizadas
    for v in ("binaria", "cinco_clases", "jerarquica"):
        d = sub(P, v)
        fig, axs = plt.subplots(1, 2, figsize=(11 if v != "binaria" else 8, 4.2 if v != "binaria" else 3.4))
        matriz_confusion(axs[0], d.y, d.pred_regla, CLASES[v], f"{NOMBRE[v]} · con la regla de decisión")
        matriz_confusion(axs[1], d.y, d.pred_argmax, CLASES[v], f"{NOMBRE[v]} · argmax")
        fig.tight_layout()
        _cerrar(fig, f"confusion_{v}")

    # curvas ROC y Precision-Recall (uno contra resto en multiclase)
    from sklearn.metrics import precision_recall_curve, roc_curve
    for v in ("binaria", "cinco_clases", "jerarquica"):
        d = sub(P, v)
        S = puntajes(d, v)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        clases = CLASES[v][1:] if v == "binaria" else CLASES[v]
        for c in clases:
            j = CLASES[v].index(c)
            yk = (d.y.to_numpy() == j).astype(int)
            color = COLOR_BIN.get(c, COLOR_CLASE.get(c))
            fpr, tpr, _ = roc_curve(yk, S[:, j])
            pr, rc, _ = precision_recall_curve(yk, S[:, j])
            axs[0].plot(fpr, tpr, color=color, label=CORTO.get(c, c))
            axs[1].plot(rc, pr, color=color, label=CORTO.get(c, c))
            axs[1].axhline(yk.mean(), color=color, ls=":", lw=1)
        axs[0].plot([0, 1], [0, 1], color=TEXTO_2, ls="--", lw=1)
        axs[0].set_xlabel("tasa de falsos positivos")
        axs[0].set_ylabel("tasa de verdaderos positivos")
        axs[0].set_title(f"{NOMBRE[v]} · ROC")
        axs[1].set_xlabel("recall")
        axs[1].set_ylabel("precisión")
        axs[1].set_title(f"{NOMBRE[v]} · Precision-Recall (punteada = azar)")
        axs[0].legend(fontsize=8)
        fig.tight_layout()
        _cerrar(fig, f"roc_pr_{v}")

    # jerárquica vs. directa (mismas filas, bootstrap pareado)
    d = diferencia_f1(P, ("jerarquica", "usuario_conocido"), ("cinco_clases", "usuario_conocido"))
    tabla(pd.DataFrame([{"comparacion": "F1 macro jerárquica − directa", **d}]), "jerarquica_vs_directa")


def _pct_quejas_a_aprobacion(d, col, v):
    if v == "binaria":
        return np.nan
    q = d[d.y > 0]
    return 100 * (q[col] == 0).mean()


def complementos_modelo(P: pd.DataFrame, df: pd.DataFrame):
    # prueba de permutación
    filas, nulos = [], []
    for v in ("binaria", "cinco_clases"):
        ruta = DIR_C / f"permutacion_{v}.csv"
        if not ruta.exists():
            continue
        n = pd.read_csv(ruta)
        nulos.append((v, n))
        filas.append({"version": v, "n_permutaciones": len(n), "f1_observado": n.f1_macro_observado.iloc[0],
                      "f1_nulo_media": n.f1_macro.mean(), "f1_nulo_max": n.f1_macro.max(),
                      "p_valor_f1": n.p_valor_f1_macro.iloc[0], "pr_auc_observado": n.pr_auc_observado.iloc[0],
                      "pr_auc_nulo_media": n.pr_auc.mean(), "p_valor_pr_auc": n.p_valor_pr_auc.iloc[0]})
    if filas:
        tabla(pd.DataFrame(filas), "permutacion_etiquetas")
        fig, axs = plt.subplots(1, len(nulos), figsize=(6 * len(nulos), 3.2))
        for ax, (v, n) in zip(np.atleast_1d(axs), nulos):
            ax.hist(n.f1_macro, bins=20, color=PALETA[0], alpha=0.8, label="etiquetas permutadas")
            ax.axvline(n.f1_macro_observado.iloc[0], color=PALETA[1], lw=2, label="observado")
            ax.set_xlabel("F1 macro")
            ax.set_title(f"{NOMBRE[v]} · {len(n)} permutaciones")
            ax.legend(fontsize=8)
        fig.tight_layout()
        _cerrar(fig, "permutacion_etiquetas")

    # curvas de validación y de aprendizaje
    for tipo, x, xlabel in (("curva_validacion", "valor", None), ("curva_aprendizaje", "n_usuarios", "usuarios en el entrenamiento")):
        datos = {v: pd.read_csv(DIR_C / f"{tipo}_{v}.csv") for v in ("binaria", "cinco_clases")
                 if (DIR_C / f"{tipo}_{v}.csv").exists()}
        if not datos:
            continue
        resumen = []
        fig, axs = plt.subplots(1, len(datos), figsize=(6 * len(datos), 3.4))
        for ax, (v, t) in zip(np.atleast_1d(axs), datos.items()):
            clave = "valor" if tipo == "curva_validacion" else "fraccion_usuarios"
            agregados = {"entrenamiento": ("pr_auc_entrenamiento", "mean"), "entrenamiento_de": ("pr_auc_entrenamiento", "std"),
                         "prueba": ("pr_auc_prueba", "mean"), "prueba_de": ("pr_auc_prueba", "std")}
            if tipo == "curva_aprendizaje":
                agregados = {"n_usuarios": ("n_usuarios", "mean"), **agregados}
            g = t.groupby(clave).agg(**agregados).reset_index()
            g.insert(0, "version", v)
            g.insert(1, "modelo", t.modelo.iloc[0])
            resumen.append(g)
            xs = g[clave] if tipo == "curva_validacion" else g.n_usuarios
            for col, color in (("entrenamiento", PALETA[6]), ("prueba", PALETA[0])):
                ax.plot(xs, g[col], "o-", color=color, label=col)
                ax.fill_between(xs, g[col] - g[f"{col}_de"], g[col] + g[f"{col}_de"], color=color, alpha=0.15)
            if tipo == "curva_validacion":
                if t.hiperparametro.iloc[0] != "shrinkage":
                    ax.set_xscale("log")
                ax.set_xlabel(f"{t.hiperparametro.iloc[0]} ({t.modelo.iloc[0]})")
            else:
                ax.set_xlabel(f"{xlabel} ({t.modelo.iloc[0]})")
            ax.set_ylabel("PR-AUC (media ± DE de 5 folds)")
            ax.set_title(NOMBRE[v])
            ax.legend(fontsize=8)
        fig.tight_layout()
        _cerrar(fig, tipo)
        tabla(pd.concat(resumen, ignore_index=True), tipo)

    # SHAP de los modelos finales
    bloques = {}
    for v in ("binaria", "cinco_clases"):
        ruta = DIR_C / f"shap_{v}.npz"
        if not ruta.exists():
            continue
        z = np.load(ruta, allow_pickle=True)
        valores, Z, cols = z["valores"], z["Z"], list(z["columnas"])
        from complementos import nombre_feature, shap_por_bloque
        bloques[NOMBRE[v]] = shap_por_bloque(valores, cols)
        a = np.abs(valores)
        if a.ndim == 2:
            imp = pd.DataFrame({"columna": cols, "media_abs_shap": a.mean(axis=0)})
        else:
            imp = pd.DataFrame({"columna": cols, "media_abs_shap": a.mean(axis=(0, 2))})
            for j, c in enumerate(REACTION_LABELS):
                imp[f"media_abs_shap_{c}"] = a[:, :, j].mean(axis=0)
        imp["feature"] = imp.columna.map(nombre_feature)
        imp["grupo"] = imp.feature.map(GRUPO)
        imp = imp.sort_values("media_abs_shap", ascending=False)
        tabla(imp, f"shap_importancia_{v}")
        _shap_figuras(v, valores, Z, cols, imp)
    if bloques:
        b = pd.DataFrame(bloques)
        b.index = [f"{g} · {GRUPOS[g]}" for g in b.index]
        tabla(b.rename_axis("grupo").reset_index(), "shap_bloques")
        fig, ax = plt.subplots(figsize=(7, 3.2))
        x = np.arange(len(b))
        for j, col in enumerate(b.columns):
            ax.barh(x + (j - 0.5) * 0.38, b[col], 0.36, color=PALETA[j], label=col)
        ax.set_yticks(x, b.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("proporción del |SHAP| medio")
        ax.set_title("Peso de cada grupo de features (modelos finales)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        _cerrar(fig, "shap_bloques")


def _shap_figuras(v, valores, Z, cols, imp):
    import shap

    if valores.ndim == 2:
        e = shap.Explanation(values=valores, data=Z, feature_names=cols)
        shap.plots.beeswarm(e, max_display=20, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 7)
        plt.title(f"{NOMBRE[v]} · SHAP (clase insatisfecho)")
        _cerrar(fig, f"shap_{v}_beeswarm")
        return
    top = imp.head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    izq = np.zeros(len(top))
    for c in REACTION_LABELS:
        ax.barh(range(len(top)), top[f"media_abs_shap_{c}"], left=izq, color=COLOR_CLASE[c], label=CORTO[c], height=0.65)
        izq += top[f"media_abs_shap_{c}"].to_numpy()
    ax.set_yticks(range(len(top)), top.columna, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("|SHAP| medio (suma de las 5 clases)")
    ax.set_title(f"{NOMBRE[v]} · 15 columnas con más peso")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _cerrar(fig, f"shap_{v}_importancia")


# ---------------------------------------------------------------------------
# 04 · Peso del usuario
# ---------------------------------------------------------------------------
def peso_usuario(P: pd.DataFrame, df: pd.DataFrame):
    # escalera de baselines
    esc = {v: pd.read_csv(DIR_C / f"escalera_{v}.csv") for v in ("binaria", "cinco_clases")
           if (DIR_C / f"escalera_{v}.csv").exists()}
    if esc:
        tabla(pd.concat([t.assign(version=v) for v, t in esc.items()], ignore_index=True), "escalera_baselines")
        fig, axs = plt.subplots(1, len(esc), figsize=(6.5 * len(esc), 3.6))
        for ax, (v, t) in zip(np.atleast_1d(axs), esc.items()):
            barras_ic(ax, t.escalon, t.f1_macro, t.f1_macro_inf, t.f1_macro_sup, color=PALETA[0])
            ax.set_xlabel("F1 macro (predicciones externas, IC 95%)")
            ax.set_title(NOMBRE[v])
            ax.set_xlim(0, None)
        fig.tight_layout()
        _cerrar(fig, "escalera_baselines")

    # usuario nuevo (sin historial ni interacciones) vs. conocido
    filas = []
    for v in ("binaria", "cinco_clases", "jerarquica"):
        for esc_ in ("usuario_conocido", "usuario_nuevo"):
            filas.append({"version": v, "escenario": esc_, **metricas_curso(sub(P, v, esc_), v)})
        d = diferencia_f1(P, (v, "usuario_conocido"), (v, "usuario_nuevo"))
        filas[-1].update({"dif_f1_conocido_menos_nuevo": d["dif"], "dif_inf": d["ic_inf"], "dif_sup": d["ic_sup"]})
    t = pd.DataFrame(filas)
    tabla(t, "usuario_nuevo_vs_conocido")
    fig, ax = plt.subplots(figsize=(7, 3))
    for j, (esc_, color) in enumerate((("usuario_conocido", PALETA[0]), ("usuario_nuevo", PALETA[3]))):
        s = t[t.escenario == esc_]
        x = np.arange(3) + (j - 0.5) * 0.38
        err = np.vstack([s.f1_macro - s.f1_macro_inf, s.f1_macro_sup - s.f1_macro])
        ax.bar(x, s.f1_macro, 0.36, color=color, label=esc_.replace("_", " "), yerr=err,
               error_kw={"ecolor": TEXTO_2, "lw": 1, "capsize": 2})
    ax.set_xticks(range(3), [NOMBRE[v] for v in ("binaria", "cinco_clases", "jerarquica")])
    ax.set_ylabel("F1 macro (IC 95%)")
    ax.set_title("Con historial (usuario conocido) vs. sin historial (usuario nuevo)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _cerrar(fig, "usuario_nuevo_vs_conocido")

    # con vs. sin historial real: filas donde el usuario aún no tiene reacciones previas (k = 0) vs. k ≥ 1
    k = df[["conv_id", "turn", "h_u_k"]]
    filas = []
    for v in ("binaria", "cinco_clases", "jerarquica"):
        d = sub(P, v).merge(k, on=["conv_id", "turn"])
        for nombre, g in (("sin reacciones previas (k = 0)", d[d.h_u_k == 0]), ("con reacciones previas (k ≥ 1)", d[d.h_u_k >= 1])):
            filas.append({"version": v, "filas": nombre, **metricas_curso(g, v)})
    tabla(pd.DataFrame(filas), "con_vs_sin_historial")

    # curva k
    ck = {v: pd.read_csv(DIR_C / f"curva_k_{v}.csv") for v in ("binaria", "cinco_clases")
          if (DIR_C / f"curva_k_{v}.csv").exists()}
    if ck:
        tabla(pd.concat([t.assign(version=v) for v, t in ck.items()], ignore_index=True), "curva_k")
        fig, axs = plt.subplots(1, len(ck), figsize=(6.5 * len(ck), 3.6))
        for ax, (v, t) in zip(np.atleast_1d(axs), ck.items()):
            x = np.arange(len(t))
            for esc_, color, nombre in (("con", PALETA[0], "con historial"), ("sin", PALETA[3], "sin historial")):
                ax.errorbar(x, t[f"f1_{esc_}"], yerr=[t[f"f1_{esc_}"] - t[f"f1_{esc_}_inf"], t[f"f1_{esc_}_sup"] - t[f"f1_{esc_}"]],
                            fmt="o-", color=color, capsize=3, label=nombre)
            ax.set_xticks(x, [f"{a}\n(n={n})" for a, n in zip(t.tramo_k, t.n_filas)], fontsize=8)
            ax.set_xlabel("reacciones previas del usuario (k)")
            ax.set_ylabel("F1 macro (IC 95%)")
            ax.set_title(NOMBRE[v])
            ax.legend(fontsize=8)
        fig.tight_layout()
        _cerrar(fig, "curva_k")


# ---------------------------------------------------------------------------
def generar_todo():
    estilo()
    plt.switch_backend("Agg")
    from datos import load_tables

    df = pd.read_parquet(TABLA_FEATURES)
    T = load_tables()
    P = pd.read_parquet(DIR_A / "predicciones.parquet")
    PE = pd.read_parquet(DIR_A / "predicciones_entrenamiento.parquet")
    D = json.loads((DIR_A / "decisiones.json").read_text(encoding="utf-8"))
    D_folds = {k: v for k, v in D.items() if k != "final_todos"}
    M = pd.read_csv(DIR_A / "modelos_internos.csv")
    S = pd.read_csv(DIR_A / "seleccion_por_fold.csv")
    eda(df, T)
    ingenieria(df, S, D)
    modelado(P, PE, D_folds, M)
    complementos_modelo(P, df)
    peso_usuario(P, df)
