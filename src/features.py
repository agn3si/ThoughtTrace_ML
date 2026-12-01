"""Ingeniería de características para P2 (reacciones), sin TF-IDF ni SVD.

Una fila = una respuesta del asistente con reacción anotada. Toda feature usa SOLO
información disponible antes de que el usuario registre su reacción:
  - el mensaje actual del usuario y la respuesta actual (ya existen al reaccionar),
  - turnos anteriores de la conversación,
  - reacciones previas del usuario con timestamp ESTRICTAMENTE anterior a la respuesta
    actual (`ts < asst_ts`). 1,112 reacciones se anotaron después de que el usuario ya
    había enviado su siguiente mensaje: el filtro por timestamp las excluye cuando
    todavía no existían.

Las features que dependen de estadísticas del conjunto de entrenamiento (tasas
suavizadas, z-score por modelo, codificación del modelo, tema) NO se calculan aquí:
aquí solo se guardan sus insumos crudos y se calculan con transformadores que se
ajustan dentro de cada fold (`transformadores.py`).

`CATALOGO` documenta cada feature: grupo, tipo, descripción e hipótesis.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

from datos import NEGATIVE_REACTIONS, build_pairs, particion_usuarios, primary_reaction
from embeddings import coseno, vectores

# ---------------------------------------------------------------------------
# Catálogo de features candidatas
# tipo: num (numérica), bin (0/1), cat (categórica), esp (transformador ajustado en el fold)
# ---------------------------------------------------------------------------
GRUPOS = {"H": "Historial de reacciones", "P": "Petición del usuario", "C": "Contenido de la respuesta",
          "E": "Estilo de la respuesta", "A": "Alcance / longitud", "X": "Contexto",
          "I": "Interacciones centradas historial × respuesta", "T": "Texto (TF-IDF → SVD)"}

CATALOGO = pd.DataFrame([
    # --- H. Historial (solo reacciones con ts < asst_ts) ---
    ("u_tasa_neg_suav", "H", "esp", "Tasa de quejas previas del usuario (todas sus conversaciones), suavizada hacia la tasa global del fold de entrenamiento: (neg + α·p0)/(k + α)", "insatisfacción en general"),
    ("u_k_prev_log", "H", "num", "log(1 + nº de reacciones previas del usuario)", "confiabilidad del historial"),
    ("u_sin_historial", "H", "bin", "1 si el usuario aún no tiene reacciones previas registradas", "primer contacto"),
    ("u_prop_content_relevance_suav", "H", "esp", "Proporción previa (suavizada) de quejas de contenido del usuario", "contenido"),
    ("u_prop_presentation_style_suav", "H", "esp", "Proporción previa (suavizada) de quejas de estilo del usuario", "estilo"),
    ("u_prop_scope_fit_suav", "H", "esp", "Proporción previa (suavizada) de quejas de alcance del usuario", "alcance"),
    ("u_prop_partial_satisfaction_suav", "H", "esp", "Proporción previa (suavizada) de satisfacción parcial del usuario", "parcial"),
    ("conv_prev_reaction", "H", "cat", "Reacción al turno anterior de esta conversación (primer_turno / sin_anotacion / etiqueta)", "racha de la conversación"),
    ("conv_racha_neg", "H", "num", "Nº de quejas consecutivas justo antes de esta respuesta en la conversación", "conversación que se descompone"),
    ("conv_tasa_neg_suav", "H", "esp", "Tasa de quejas previas dentro de esta conversación, suavizada", "insatisfacción en la conversación"),
    # --- P. Petición del usuario (mensaje actual, anterior a la respuesta) ---
    ("user_log_palabras", "P", "num", "log(1 + palabras del mensaje del usuario)", "peticiones largas = más exigentes"),
    ("user_es_saludo", "P", "bin", "El mensaje es solo un saludo (hi/hello/hey…, ≤ 6 palabras)", "aprobación (respuesta trivial)"),
    ("user_corrige", "P", "bin", "El mensaje corrige o reclama al asistente (no, I meant, again, still, instead, too long…)", "insatisfacción (conversación que va mal)"),
    ("user_agradece", "P", "bin", "El mensaje agradece o elogia (thanks, great, perfect…)", "aprobación"),
    ("user_pide_brevedad", "P", "bin", "Pide brevedad (short, brief, concise, in N words…)", "alcance"),
    ("user_pide_formato", "P", "bin", "Pide un formato (table, list, bullets, step by step…)", "estilo"),
    ("user_n_restricciones", "P", "num", "Nº de restricciones explícitas: cifras, monedas, under/only/without/must/budget…", "contenido / alcance"),
    ("user_tiene_pregunta", "P", "bin", "El mensaje contiene '?'", "contenido"),
    ("user_informal", "P", "num", "Índice de informalidad 0–1 (minúscula inicial, sin puntuación final, jerga, todo en minúsculas)", "estilo (desajuste de registro)"),
    # --- C. Contenido de la respuesta ---
    ("rel_cos_user_resp", "C", "num", "Similitud coseno (MiniLM) entre el mensaje del usuario y la respuesta", "contenido (¿contestó lo pedido?)"),
    ("rel_cos_prevresp_resp", "C", "num", "Similitud coseno entre la respuesta anterior y la actual (NaN en el turno 1)", "contenido (se repite)"),
    ("rel_cobertura_restricciones", "C", "num", "Fracción de cifras y nombres propios del mensaje que reaparecen en la respuesta (NaN si no hay)", "contenido (ignora restricciones)"),
    ("resp_rechazo", "C", "bin", "La respuesta se niega o se disculpa (I can't, as an AI, I'm unable…)", "contenido"),
    ("resp_desactualizada", "C", "bin", "La respuesta admite no tener información actual (knowledge cutoff, no real-time…)", "contenido"),
    ("resp_especificidad", "C", "num", "Cifras + nombres propios por cada 100 palabras de la respuesta", "contenido (genérica vs. concreta)"),
    ("resp_generica", "C", "num", "Frases de relleno por cada 100 palabras (it depends, generally, consider…)", "contenido (vaga)"),
    ("resp_pide_aclaracion", "C", "bin", "Respuesta corta (< 150 palabras) que hace preguntas al usuario", "contenido / alcance"),
    # --- E. Estilo ---
    ("resp_dens_markdown", "E", "num", "Encabezados + viñetas + listas numeradas + negritas por cada 100 palabras", "estilo"),
    ("resp_dens_tablas", "E", "num", "Filas de tabla markdown por cada 100 palabras", "estilo"),
    ("resp_dens_emojis", "E", "num", "Emojis por cada 100 palabras", "estilo"),
    ("resp_otro_alfabeto", "E", "num", "Exceso de letras no latinas en la respuesta respecto al mensaje (respuesta en otro idioma)", "estilo / contenido"),
    ("resp_exclam_100p", "E", "num", "Signos '!' por cada 100 palabras", "estilo (tono)"),
    ("resp_adulacion_inicio", "E", "bin", "Empieza con adulación o fórmula (Great question!, Absolutely!, I'd be happy…)", "estilo"),
    ("resp_cierra_con_oferta", "E", "bin", "Termina ofreciendo más ayuda (Would you like…?, Let me know…)", "estilo"),
    ("resp_long_oracion_log", "E", "num", "log(1 + palabras promedio por oración)", "estilo (legibilidad)"),
    ("desajuste_registro", "E", "num", "user_informal × log(1 + densidad de markdown): usuario informal recibe respuesta muy formateada", "estilo"),
    # --- A. Alcance / longitud ---
    ("resp_log_palabras", "A", "num", "log(1 + palabras de la respuesta)", "alcance"),
    ("rel_log_ratio_resp_user", "A", "num", "log(1+palabras respuesta) − log(1+palabras mensaje)", "alcance (desproporción)"),
    ("rel_log_ratio_resp_prev", "A", "num", "log(1+palabras respuesta) − log(1+palabras respuesta anterior) (NaN en el turno 1)", "alcance (cambio de longitud)"),
    ("brevedad_x_largo", "A", "num", "user_pide_brevedad × resp_log_palabras: pidió algo breve y la respuesta es larga", "alcance"),
    ("resp_n_items_log", "A", "num", "log(1 + viñetas + elementos numerados)", "alcance (demasiadas opciones)"),
    ("resp_largo_vs_modelo", "A", "esp", "z-score de resp_log_palabras respecto a la media/desv. de ese LLM (fold de entrenamiento)", "alcance (inusualmente larga para el modelo)"),
    # --- X. Contexto ---
    ("is_first_turn", "X", "bin", "1 si es el primer turno de la conversación", "más quejas al inicio"),
    ("log_turn", "X", "num", "log(número de turno)", "posición en la conversación"),
    ("latencia_log", "X", "num", "log(1 + segundos que tardó el asistente en responder)", "respuestas rápidas = más simples"),
    ("tasa_insat_modelo_te", "X", "esp", "Tasa de insatisfacción del LLM (codificación por objetivo con cross-fitting agrupado por usuario)", "calidad del modelo de LLM"),
    ("tema_tarea", "X", "esp", "Tema de la tarea: cluster KMeans (k=10) del embedding del primer mensaje (ajustado en el fold)", "tipo de tarea"),
    # --- I. Interacciones CENTRADAS historial × respuesta (transformador en el fold) ---
    ("ix_alcance_x_largo", "I", "esp", "z(u_prop_scope_fit_suav) × z(resp_log_palabras): quien suele quejarse del alcance recibe una respuesta más larga de lo normal (z-scores con media y DE del fold de entrenamiento)", "alcance"),
    ("ix_estilo_x_markdown", "I", "esp", "z(u_prop_presentation_style_suav) × z(log(1 + densidad de markdown)): quien suele quejarse del estilo recibe más formato de lo normal", "estilo"),
    ("ix_contenido_x_restricciones", "I", "esp", "z(u_prop_content_relevance_suav) × z(user_n_restricciones): quien suele quejarse del contenido hace una petición con más restricciones de lo normal", "contenido"),
    # --- T. Texto vectorizado (bloque; no pasa por la selección de features sueltas) ---
    ("texto_svd", "T", "esp", "TF-IDF (texto crudo, n-gramas 1–3, min_df = 5) → SVD truncada de la respuesta actual (100 componentes), el mensaje actual del usuario (40) y el primer mensaje de la conversación (20); vectorizador y SVD ajustados en el fold", "palabras y temas del texto"),
], columns=["feature", "grupo", "tipo", "descripcion", "hipotesis"])

# Columnas que NUNCA pueden ser entrada (fuga o información del futuro)
PROHIBIDAS = {"y5", "y_bin", "y_lbl", "reaction_texts", "reaction_labels", "reaction_ts", "user_id", "conv_id",
              "task_summary", "task_expectation", "n_messages", "updated_at", "split", "fold",
              "n_reacciones_resp", "multi_etiqueta"}

# Insumos crudos que consumen los transformadores (no son features por sí mismos)
HIST_CRUDAS = ["h_u_k", "h_u_neg"] + [f"h_u_cnt_{c}" for c in NEGATIVE_REACTIONS] + ["h_conv_k", "h_conv_neg"]
N_EMB_TEMA = 384
EMB_TEMA = [f"emb1_{i}" for i in range(N_EMB_TEMA)]

# ---------------------------------------------------------------------------
# Expresiones regulares (revisadas a mano con ejemplos en los notebooks 03–05)
# ---------------------------------------------------------------------------
I = re.I
RE_SALUDO = re.compile(r"^\W*(hi|hello|hey|hiya|howdy|greetings|good (morning|afternoon|evening)|yo)\b", I)
RE_CORRIGE = re.compile(
    r"^\W*(no|nope|nah|wrong)\b|not what i|i meant|i said|\bagain\b|\bstill\b|\binstead\b|you didn'?t|you did not|"
    r"that'?s (wrong|not|incorrect)|(doesn'?t|does not|didn'?t) (work|help|answer)|not (helpful|correct|right|quite|really)|"
    r"\bactually\b|try again|you (forgot|missed|ignored)|too (long|short|much|many|vague|generic|complicated)|"
    r"\bshorter\b|more specific|less (detail|text|words)", I)
RE_AGRADECE = re.compile(r"\b(thanks?|thank you|thx|ty|great|perfect|awesome|excellent|amazing|nice|cool|love it|"
                         r"helpful|that works|sounds good)\b", I)
RE_BREVEDAD = re.compile(r"\b(?:short|shorter|brief|briefly|concise|quick|quickly|summar\w*|tl;?dr|one[- ]liner|"
                         r"in (?:\d+|one|two|three|a few) (?:words?|sentences?|bullets?|lines?|points?|paragraphs?))\b", I)
RE_FORMATO = re.compile(r"\b(?:table|list|bullet\w*|step[- ]by[- ]step|format\w*|paragraphs?|email|outline|csv|"
                        r"numbered|headings?)\b", I)
RE_RESTRICCION = re.compile(r"\b(under|below|less than|at most|no more than|maximum|max|only|without|must|budget|"
                            r"within|exactly|at least|vegetarian|vegan|gluten|cheap|affordable|free)\b", I)
RE_NUMERO = re.compile(r"[$€£¥]\s?\d[\d,.]*|\b\d+(?:[.,]\d+)?\b")
RE_NOMBRE_PROPIO = re.compile(r"(?<=[a-z,;:] )[A-Z][a-zA-Z]{2,}")
RE_SLANG = re.compile(r"\b(idk|u|ur|pls|plz|cuz|coz|gonna|wanna|gotta|lol|tbh|btw|im|dont|cant|wont|ya|yea|yeah|"
                      r"thx|smth|sth|bc)\b", I)
RE_RECHAZO = re.compile(r"\b(i can'?t|i cannot|i'?m (not able|unable)|i am (not able|unable)|as an ai|"
                        r"i don'?t have (access|the ability)|i'?m sorry,? but|i apologi[sz]e,? but)", I)
RE_DESACT = re.compile(r"(as of my (last|latest) (update|knowledge|training)|knowledge cut-?off|my training data|"
                       r"real-time (data|information|access)|i don'?t have (real-time|current|up-to-date|live)|"
                       r"(can'?t|cannot|unable to) (browse|access the internet|access current)|"
                       r"not have access to (the internet|current|real))", I)
RE_GENERICA = re.compile(r"\b(it depends|depending on|there are (many|several|various)|generally|in general|typically|"
                         r"usually|you may want to|you might want to|consider|it'?s important to|keep in mind|"
                         r"various factors)\b", I)
RE_ADULACION = re.compile(r"^\W*(great|excellent|good|fantastic|wonderful|what a|absolutely|of course|certainly|sure|"
                          r"i'?d (be )?(happy|love|glad)|happy to|i love)", I)
RE_OFERTA = re.compile(r"(would you like|do you want|let me know|if you('?d)? like|i can also|shall i|want me to|"
                       r"feel free|happy to help|need (any )?more|any other questions)", I)
RE_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U0001F000-\U0001F2FF☀-➿⭐⭕]")
RE_LETRA = re.compile(r"[^\W\d_]")
RE_LATINA = re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]")
RE_ORACION = re.compile(r"[.!?]+(?:\s|$)|\n+")
# Markdown (mismas reglas que tt_utils.text_features de la 1.ª iteración)
RE_HEADER = re.compile(r"(?m)^\s*#{1,6}\s")
RE_BULLET = re.compile(r"(?m)^\s*[-*•]\s")
RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s")
RE_BOLD = re.compile(r"\*\*[^*]+\*\*")
RE_TABLA = re.compile(r"(?m)^\s*\|.*\|\s*$")


# ---------------------------------------------------------------------------
# Funciones por texto (no ajustan nada: se pueden calcular para todas las filas)
# ---------------------------------------------------------------------------
def n_palabras(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len().fillna(0).astype(float)


def frac_no_latina(t: str) -> float:
    letras = len(RE_LETRA.findall(t))
    return 0.0 if letras == 0 else 1 - len(RE_LATINA.findall(t)) / letras


def informalidad(t: str) -> float:
    t = t.strip()
    if not t:
        return 0.0
    marcas = [t[0].islower(), t[-1] not in ".!?", bool(RE_SLANG.search(t)), t == t.lower() and any(c.isalpha() for c in t)]
    return sum(marcas) / 4


def long_oracion(t: str) -> float:
    oraciones = [o for o in RE_ORACION.split(t) if o.strip()]
    if not oraciones:
        return 0.0
    return float(np.mean([len(o.split()) for o in oraciones]))


def cobertura(user: str, resp: str) -> float:
    """Fracción de cifras y nombres propios del mensaje que reaparecen en la respuesta."""
    claves = {m.group(0).strip("$€£¥ ").lower() for m in RE_NUMERO.finditer(user)}
    claves |= {w.lower() for w in RE_NOMBRE_PROPIO.findall(user)}
    claves = {c for c in claves if c}
    if not claves:
        return np.nan
    r = resp.lower()
    return sum(c in r for c in claves) / len(claves)


def features_peticion(user: pd.Series) -> pd.DataFrame:
    u = user.fillna("")
    w = n_palabras(u)
    out = pd.DataFrame(index=u.index)
    out["user_log_palabras"] = np.log1p(w)
    out["user_es_saludo"] = (u.str.contains(RE_SALUDO) & (w <= 6)).astype(int)
    out["user_corrige"] = u.str.contains(RE_CORRIGE).astype(int)
    out["user_agradece"] = u.str.contains(RE_AGRADECE).astype(int)
    out["user_pide_brevedad"] = u.str.contains(RE_BREVEDAD).astype(int)
    out["user_pide_formato"] = u.str.contains(RE_FORMATO).astype(int)
    out["user_n_restricciones"] = u.str.count(RE_NUMERO) + u.str.count(RE_RESTRICCION)
    out["user_tiene_pregunta"] = u.str.contains(r"\?").astype(int)
    out["user_informal"] = u.map(informalidad)
    return out


def features_respuesta(resp: pd.Series, user: pd.Series, prev_resp: pd.Series) -> pd.DataFrame:
    r, u, p = resp.fillna(""), user.fillna(""), prev_resp
    w = n_palabras(r)
    p100 = w.clip(lower=1) / 100
    out = pd.DataFrame(index=r.index)
    # C. contenido
    out["rel_cobertura_restricciones"] = [cobertura(a, b) for a, b in zip(u, r)]
    out["resp_rechazo"] = r.str.contains(RE_RECHAZO).astype(int)
    out["resp_desactualizada"] = r.str.contains(RE_DESACT).astype(int)
    out["resp_especificidad"] = (r.str.count(RE_NUMERO) + r.str.count(RE_NOMBRE_PROPIO)) / p100
    out["resp_generica"] = r.str.count(RE_GENERICA) / p100
    out["resp_pide_aclaracion"] = ((w < 150) & r.str.contains(r"\?")).astype(int)
    # E. estilo
    md = r.str.count(RE_HEADER) + r.str.count(RE_BULLET) + r.str.count(RE_NUMBERED) + r.str.count(RE_BOLD)
    out["resp_dens_markdown"] = md / p100
    out["resp_dens_tablas"] = r.str.count(RE_TABLA) / p100
    out["resp_dens_emojis"] = r.str.count(RE_EMOJI) / p100
    out["resp_otro_alfabeto"] = (r.map(frac_no_latina) - u.map(frac_no_latina)).clip(lower=0)
    out["resp_exclam_100p"] = r.str.count("!").clip(upper=200) / p100
    out["resp_adulacion_inicio"] = r.str.slice(0, 120).str.contains(RE_ADULACION).astype(int)
    out["resp_cierra_con_oferta"] = r.str.slice(-300).str.contains(RE_OFERTA).astype(int)
    out["resp_long_oracion_log"] = np.log1p(r.map(long_oracion))
    # A. alcance
    out["resp_log_palabras"] = np.log1p(w)
    out["rel_log_ratio_resp_user"] = np.log1p(w) - np.log1p(n_palabras(u))
    wp = n_palabras(p)
    out["rel_log_ratio_resp_prev"] = np.where(p.isna(), np.nan, np.log1p(w) - np.log1p(wp))
    out["resp_n_items_log"] = np.log1p(r.str.count(RE_BULLET) + r.str.count(RE_NUMBERED))
    return out


# ---------------------------------------------------------------------------
# Historial (solo reacciones con timestamp estrictamente anterior a la respuesta)
# ---------------------------------------------------------------------------
def historial(pairs: pd.DataFrame) -> pd.DataFrame:
    """Conteos crudos previos por usuario y por conversación + reacción previa y racha.

    Un evento = una respuesta con al menos una reacción; su instante = primera reacción
    registrada (`reaction_ts`) y su etiqueta = `primary_reaction`. Para la fila i solo
    cuentan eventos del mismo usuario con ts < asst_ts_i (nunca la propia respuesta).
    """
    ev = pairs.loc[pairs.reaction_labels.str.len() > 0, ["user_id", "conv_id", "turn", "reaction_ts"]].copy()
    ev["lab"] = pairs.loc[ev.index, "reaction_labels"].map(primary_reaction)
    ev["neg"] = (ev.lab != "explicit_affirmation").astype(int)
    out = {c: np.zeros(len(pairs)) for c in HIST_CRUDAS + ["conv_racha_neg"]}
    prev = np.array(["primer_turno"] * len(pairs), dtype=object)
    pos = {i: k for k, i in enumerate(pairs.index)}
    ev_por_user = {u: g.sort_values("reaction_ts") for u, g in ev.groupby("user_id")}
    for uid, filas in pairs.groupby("user_id"):
        e = ev_por_user.get(uid)
        for r in filas.itertuples():
            k = pos[r.Index]
            if e is None or pd.isna(r.asst_ts):
                if r.turn > 1:
                    prev[k] = "sin_anotacion"
                continue
            vis = e[(e.reaction_ts < r.asst_ts) & ~((e.conv_id == r.conv_id) & (e.turn == r.turn))]
            out["h_u_k"][k] = len(vis)
            out["h_u_neg"][k] = vis.neg.sum()
            for c in NEGATIVE_REACTIONS:
                out[f"h_u_cnt_{c}"][k] = (vis.lab == c).sum()
            vc = vis[(vis.conv_id == r.conv_id) & (vis.turn < r.turn)].sort_values("turn")
            out["h_conv_k"][k] = len(vc)
            out["h_conv_neg"][k] = vc.neg.sum()
            racha = 0
            for n in vc.neg.to_numpy()[::-1]:
                if n == 0:
                    break
                racha += 1
            out["conv_racha_neg"][k] = racha
            if r.turn > 1:
                ant = vc[vc.turn == r.turn - 1]
                prev[k] = ant.lab.iloc[0] if len(ant) else "sin_anotacion"
    res = pd.DataFrame(out, index=pairs.index)
    res["conv_prev_reaction"] = prev
    res["u_k_prev_log"] = np.log1p(res.h_u_k)
    res["u_sin_historial"] = (res.h_u_k == 0).astype(int)
    return res


# ---------------------------------------------------------------------------
# Tabla completa
# ---------------------------------------------------------------------------
def construir_tabla(T: dict, emb: pd.DataFrame) -> pd.DataFrame:
    """Tabla de modelado: ids, objetivo, features candidatas e insumos de los transformadores."""
    pairs = build_pairs(T)
    g = pairs.groupby("conv_id")
    pairs["prev_asst_idx"] = g.asst_idx.shift()
    pairs["prev_asst_text"] = g.asst_text.shift()          # NaN en el turno 1
    first = pairs[pairs.turn == 1].set_index("conv_id")
    pairs["first_user_idx"] = pairs.conv_id.map(first.user_idx)
    pairs["first_user_text"] = pairs.conv_id.map(first.user_text)

    H = historial(pairs)
    P = features_peticion(pairs.user_text)
    R = features_respuesta(pairs.asst_text, pairs.user_text, pairs.prev_asst_text)

    # Similitudes con embeddings congelados
    e_user = vectores(emb, pairs.conv_id, pairs.user_idx)
    e_resp = vectores(emb, pairs.conv_id, pairs.asst_idx.fillna(-1).astype(int))
    e_prev = vectores(emb, pairs.conv_id, pairs.prev_asst_idx.fillna(-1).astype(int))
    S = pd.DataFrame(index=pairs.index)
    S["rel_cos_user_resp"] = coseno(e_user, e_resp)
    S["rel_cos_prevresp_resp"] = np.where(pairs.prev_asst_idx.isna(), np.nan, coseno(e_prev, e_resp))

    X = pd.DataFrame(index=pairs.index)
    X["is_first_turn"] = (pairs.turn == 1).astype(int)
    X["log_turn"] = np.log(pairs.turn)
    X["latencia_log"] = np.log1p((pairs.asst_ts - pairs.user_ts).dt.total_seconds().clip(lower=0))

    df = pd.concat([pairs, H, P, R, S, X], axis=1)
    df["brevedad_x_largo"] = df.user_pide_brevedad * df.resp_log_palabras
    df["desajuste_registro"] = df.user_informal * np.log1p(df.resp_dens_markdown)

    # Objetivo: solo respuestas con reacción anotada
    df = df[df.reaction_labels.str.len() > 0].copy()
    df["y5"] = df.reaction_labels.map(primary_reaction)
    df["y_bin"] = (df.y5 != "explicit_affirmation").astype(int)
    df["n_reacciones_resp"] = df.reaction_labels.str.len()
    df["multi_etiqueta"] = (df.n_reacciones_resp > 1).astype(int)
    df["reaction_texts"] = df.reaction_texts.map(lambda l: " || ".join(l))  # solo para revisar errores

    # Embedding del primer mensaje (insumo del transformador de tema)
    E1 = vectores(emb, df.conv_id, df.first_user_idx.astype(int))
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(E1, columns=EMB_TEMA)], axis=1)

    # Partición 80/20 de usuarios; solo se usa para que el análisis descriptivo de cada feature se
    # haga con los usuarios de entrenamiento. La CV anidada usa a todos los usuarios.
    df["split"] = particion_usuarios(df)

    ids = ["conv_id", "user_id", "turn", "user_idx", "asst_idx", "asst_ts", "model_name", "model_provider",
           "task_num", "conv_num", "split", "y5", "y_bin", "n_reacciones_resp", "multi_etiqueta"]
    textos = ["user_text", "asst_text", "prev_asst_text", "first_user_text", "reaction_texts"]
    feats = [f for f in CATALOGO.feature if f in df.columns]
    return df[ids + textos + feats + HIST_CRUDAS + EMB_TEMA].copy()
