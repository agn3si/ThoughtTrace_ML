"""Plantilla de análisis por feature para los notebooks de ingeniería de características.

Todas las funciones reciben SOLO filas de entrenamiento (el hold-out nunca se mira aquí).

Para cada feature:
  - resumen: faltantes, % distinto de cero, mediana, rango intercuartil;
  - asociación con insatisfacción (binaria): Spearman (y p), información mutua, diferencia
    de medias estandarizada; y con el TIPO de queja (entre insatisfechas): Kruskal–Wallis
    o χ² y su tamaño de efecto (ε² o V de Cramér);
  - tasa de insatisfacción por intervalos (cuantiles) con IC de Wilson y composición de
    las 5 clases por intervalo;
  - figura de 3 paneles.
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from datos import CORTO, NEGATIVE_REACTIONS, REACTION_LABELS
from features import CATALOGO
from figuras import COLOR_BIN, PALETA, TEXTO_2, composicion_apilada

TIPO = dict(zip(CATALOGO.feature, CATALOGO.tipo))
DESC = dict(zip(CATALOGO.feature, CATALOGO.descripcion))
HIPO = dict(zip(CATALOGO.feature, CATALOGO.hipotesis))


def materializar(tr: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Calcula las features 'esp' (transformadores) ajustados con estas filas de entrenamiento,
    en su escala original (sin estandarizar), y las une a `tr`."""
    from transformadores import IX_ENTRADAS, HistorialSuavizado, Interacciones, LargoVsModelo, TasaInsatModelo, TemaTarea
    from features import EMB_TEMA, HIST_CRUDAS

    d = tr.copy()
    hist = [f for f in HistorialSuavizado.SALIDAS if f in features]
    if hist:
        h = HistorialSuavizado(salidas=tuple(hist)).fit(d[HIST_CRUDAS])
        d[hist] = h.transform(d[HIST_CRUDAS])
    ix = [f for f in Interacciones.SALIDAS if f in features]
    if ix:
        d[ix] = Interacciones(salidas=tuple(ix)).fit(d[IX_ENTRADAS]).transform(d[IX_ENTRADAS])
    if "resp_largo_vs_modelo" in features:
        d["resp_largo_vs_modelo"] = LargoVsModelo().fit_transform(d[["model_name", "resp_log_palabras"]])[:, 0]
    if "tasa_insat_modelo_te" in features:
        d["tasa_insat_modelo_te"] = TasaInsatModelo().fit_transform(d[["model_name", "user_id", "y_bin"]])[:, 0]
    if "tema_tarea" in features:
        d["tema_tarea"] = TemaTarea(10).fit(d[EMB_TEMA]).transform(d[EMB_TEMA]).argmax(axis=1).astype(str)
    return d


def _wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def intervalos(d: pd.DataFrame, f: str, n_bins: int = 5) -> pd.Series:
    x = d[f]
    if TIPO.get(f) in ("bin", "cat") or x.nunique() <= 6 or f == "tema_tarea":
        return x.astype(str).fillna("NaN")
    # cuantiles sobre los valores ≠ 0 si hay muchos ceros (variables con masa en 0)
    if (x == 0).mean() > 0.4:
        nz = x[x > 0]
        cortes = np.unique(np.quantile(nz.dropna(), np.linspace(0, 1, min(n_bins, 4) + 1)))
        b = pd.cut(x, np.r_[-np.inf, 0, cortes[1:-1], np.inf], include_lowest=True)
    else:
        b = pd.qcut(x, n_bins, duplicates="drop")
    b = b.astype(str)
    b[x.isna()] = "NaN"
    return b


def tabla_intervalos(d: pd.DataFrame, f: str, n_bins: int = 5) -> pd.DataFrame:
    b = intervalos(d, f, n_bins)
    filas = []
    for nivel, g in d.groupby(b, sort=False):
        lo, hi = _wilson(g.y_bin.sum(), len(g))
        fila = {"intervalo": nivel, "n": len(g), "tasa_insat": g.y_bin.mean(), "ic_inf": lo, "ic_sup": hi}
        for c in REACTION_LABELS:
            fila[c] = (g.y5 == c).mean()
        filas.append(fila)
    t = pd.DataFrame(filas)
    # orden natural de los intervalos numéricos
    def clave(s):
        try:
            return float(str(s).strip("([").split(",")[0])
        except ValueError:
            return np.inf if s == "NaN" else hash(s) % 1000
    return t.sort_values("intervalo", key=lambda s: s.map(clave)).reset_index(drop=True)


def asociacion(d: pd.DataFrame, f: str) -> dict:
    x = d[f]
    out = {"feature": f, "tipo": TIPO.get(f, "?"), "faltantes_%": 100 * x.isna().mean()}
    ins = d[d.y_bin == 1]
    if TIPO.get(f) == "cat" or f == "tema_tarea":
        ct = pd.crosstab(x.astype(str), d.y_bin)
        chi2, p, _, _ = stats.chi2_contingency(ct)
        out.update({"estadistico_bin": "χ²", "valor_bin": chi2, "p_bin": p,
                    "efecto_bin": np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))})
        ct2 = pd.crosstab(ins[f].astype(str), ins.y5)
        chi2b, p2, _, _ = stats.chi2_contingency(ct2)
        out.update({"estadistico_queja": "χ²", "p_queja": p2,
                    "efecto_queja": np.sqrt(chi2b / (ct2.values.sum() * (min(ct2.shape) - 1)))})
        xm = x.astype("category").cat.codes.to_numpy()[:, None]
        out["info_mutua"] = mutual_info_classif(xm, d.y_bin, discrete_features=True, random_state=0)[0]
        return out
    xv = x.astype(float)
    ok = xv.notna()
    rho, p = stats.spearmanr(xv[ok], d.y_bin[ok])
    m1, m0 = xv[d.y_bin == 1].mean(), xv[d.y_bin == 0].mean()
    sd = xv.std()
    out.update({"pct_no_cero": 100 * (xv[ok] != 0).mean(), "mediana": xv.median(),
                "estadistico_bin": "Spearman", "valor_bin": rho, "p_bin": p,
                "efecto_bin": (m1 - m0) / sd if sd > 0 else 0.0})
    grupos = [ins.loc[ins.y5 == c, f].dropna().astype(float) for c in NEGATIVE_REACTIONS]
    grupos = [g for g in grupos if len(g) > 0]
    try:
        H, p2 = stats.kruskal(*grupos)
        n = sum(len(g) for g in grupos)
        out.update({"estadistico_queja": "Kruskal-Wallis", "p_queja": p2, "efecto_queja": (H - len(grupos) + 1) / (n - len(grupos))})
    except ValueError:
        out.update({"estadistico_queja": "Kruskal-Wallis", "p_queja": np.nan, "efecto_queja": np.nan})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["info_mutua"] = mutual_info_classif(xv.fillna(xv.median()).to_numpy()[:, None], d.y_bin,
                                                discrete_features=TIPO.get(f) == "bin", random_state=0)[0]
    return out


def tabla_asociacion(d: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    t = pd.DataFrame([asociacion(d, f) for f in features]).set_index("feature")
    cols = ["tipo", "faltantes_%", "pct_no_cero", "mediana", "estadistico_bin", "valor_bin", "p_bin", "efecto_bin",
            "info_mutua", "estadistico_queja", "p_queja", "efecto_queja"]
    return t[[c for c in cols if c in t.columns]]


def grafica(d: pd.DataFrame, f: str, n_bins: int = 5, guardar_como: str | None = None):
    """Distribución por satisfacción · tasa de insatisfacción por intervalo (IC 95%) · composición de clases."""
    t = tabla_intervalos(d, f, n_bins)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1.3]})
    ax = axs[0]
    if TIPO.get(f) in ("bin", "cat") or f == "tema_tarea" or d[f].nunique() <= 6:
        ct = pd.crosstab(d[f].astype(str), d.y_bin, normalize="columns")
        x = np.arange(len(ct))
        ax.bar(x - 0.2, ct[0], 0.38, color=COLOR_BIN["satisfecho"], label="satisfecho")
        ax.bar(x + 0.2, ct[1], 0.38, color=COLOR_BIN["insatisfecho"], label="insatisfecho")
        ax.set_xticks(x, ct.index, rotation=30, ha="right")
        ax.set_ylabel("proporción dentro de cada grupo")
    else:
        v = d[f].astype(float)
        lo, hi = np.nanpercentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 30)
        for yb, nom in ((0, "satisfecho"), (1, "insatisfecho")):
            ax.hist(v[d.y_bin == yb].clip(lo, hi), bins=bins, density=True, histtype="step", lw=2,
                    color=COLOR_BIN[nom], label=nom)
        ax.set_ylabel("densidad")
    ax.legend(fontsize=8)
    ax.set_title("Distribución")
    ax = axs[1]
    pos = np.arange(len(t))
    ax.errorbar(pos, t.tasa_insat, yerr=[t.tasa_insat - t.ic_inf, t.ic_sup - t.tasa_insat], fmt="o-",
                color=PALETA[1], ms=6, capsize=3, lw=2)
    ax.axhline(d.y_bin.mean(), color=TEXTO_2, ls="--", lw=1)
    ax.set_xticks(pos, [str(s)[:18] for s in t.intervalo], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("tasa de insatisfacción")
    ax.set_title("Insatisfacción por intervalo (IC 95%)")
    for i, n in enumerate(t.n):
        ax.annotate(f"n={n}", (i, t.ic_inf.iloc[i]), textcoords="offset points", xytext=(0, -12), ha="center",
                    fontsize=7, color=TEXTO_2)
    ax = axs[2]
    composicion_apilada(ax, t.set_index(t.intervalo.astype(str).str.slice(0, 18)))
    ax.set_xlabel("proporción de cada reacción")
    import textwrap
    fig.tight_layout()
    fig.suptitle(textwrap.fill(f"{f} — {DESC.get(f, '')}", 150), fontsize=10, x=0.01, ha="left", y=1.03)
    if guardar_como:
        from figuras import guardar
        guardar(fig, guardar_como)
    plt.show()
    return t


def heatmap_correlacion(d: pd.DataFrame, features: list[str], titulo: str = "", ax=None):
    cols = [f for f in features if TIPO.get(f) not in ("cat",) and f != "tema_tarea"]
    R = d[cols].astype(float).corr(method="spearman")
    if ax is None:
        _, ax = plt.subplots(figsize=(0.55 * len(cols) + 2, 0.5 * len(cols) + 1.5))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j:
                ax.text(j, i, f"{R.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(R.iloc[i, j]) > 0.6 else "#191919")
    plt.colorbar(im, ax=ax, fraction=0.03, label="Spearman")
    ax.set_title(titulo)
    return R


def ejemplos(d: pd.DataFrame, f: str, valor=1, n: int = 4, col_texto: str = "user_text", seed: int = 0) -> pd.DataFrame:
    """Ejemplos reales donde la feature toma `valor` (para revisar las regex a mano)."""
    g = d[d[f] == valor]
    if g.empty:
        return g
    m = g.sample(min(n, len(g)), random_state=seed)
    out = m[[col_texto, "y5"]].copy()
    out[col_texto] = out[col_texto].str.slice(0, 220).str.replace("\n", " ")
    out["y5"] = out.y5.map(CORTO)
    return out


