"""Carga del JSONL de ThoughtTrace, aplanado en tablas y tabla de turnos.

Adaptado de `proyectoML-main/src/tt_utils.py` (1.ª iteración).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from config import CONTEOS_ESPERADOS, HF_FILE, HF_REPO, RAW_PATH, SEED

REACTION_LABELS = ["explicit_affirmation", "content_relevance", "presentation_style", "scope_fit",
                   "partial_satisfaction"]
NEGATIVE_REACTIONS = REACTION_LABELS[1:]
# Nombres cortos para tablas y figuras
CORTO = {"explicit_affirmation": "aprobación", "content_relevance": "contenido",
         "presentation_style": "estilo", "scope_fit": "alcance", "partial_satisfaction": "parcial"}


def load_raw(path=RAW_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _parse_ids(conv_id: str) -> tuple[str, int, int]:
    m = re.match(r"user(\d+)_task(\d+)_conversation(\d+)", conv_id)
    return f"user{m.group(1)}", int(m.group(2)), int(m.group(3))


def build_tables(rows: list[dict]) -> dict[str, pd.DataFrame]:
    """conversations, messages y thoughts como DataFrames planos.

    Solo se conservan las columnas necesarias para P2. `task_summary`, `task_expectation`
    y la encuesta NO se cargan (no se usan como entrada).
    """
    convs, msgs, thoughts = [], [], []
    for r in rows:
        user_id, task_num, conv_num = _parse_ids(r["id"])
        convs.append({"conv_id": r["id"], "user_id": user_id, "task_num": task_num, "conv_num": conv_num,
                      "model_name": r["model_name"], "model_provider": r["model_provider"]})
        turn = 0
        for idx, m in enumerate(r["messages"]):
            if m["type"] == "user":
                turn += 1
            items = m.get("reasons", []) if m["type"] == "user" else m.get("reactions", [])
            msgs.append({"conv_id": r["id"], "user_id": user_id, "msg_idx": idx, "turn": turn, "type": m["type"],
                         "timestamp": m["timestamp"], "content": m["content"] or ""})
            kind = "reason" if m["type"] == "user" else "reaction"
            for j, t in enumerate(items):
                thoughts.append({"conv_id": r["id"], "user_id": user_id, "msg_idx": idx, "turn": turn,
                                 "kind": kind, "thought_idx": j, "label": t["label"],
                                 "content": t["content"] or "", "timestamp": t["timestamp"]})
    conv = pd.DataFrame(convs)
    msg = pd.DataFrame(msgs)
    msg["timestamp"] = pd.to_datetime(msg["timestamp"], utc=True, format="ISO8601")
    th = pd.DataFrame(thoughts)
    th["timestamp"] = pd.to_datetime(th["timestamp"], utc=True, format="ISO8601")
    return {"conversations": conv, "messages": msg, "thoughts": th}


def descargar_si_falta() -> None:
    """Descarga el JSONL desde Hugging Face (SCAI-JHU/ThoughtTrace, CC BY 4.0) solo si no está en disco."""
    if RAW_PATH.exists():
        return
    from huggingface_hub import hf_hub_download

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=RAW_PATH.parent)


def load_tables() -> dict[str, pd.DataFrame]:
    """Descarga si hace falta, aplana el JSONL y verifica los conteos publicados."""
    descargar_si_falta()
    T = build_tables(load_raw())
    conteos = {k: len(T[k]) for k in CONTEOS_ESPERADOS}
    assert conteos == CONTEOS_ESPERADOS, f"conteos distintos a los esperados: {conteos}"
    return T


def primary_reaction(labels: list[str]) -> str:
    """Si una respuesta tiene varias reacciones, se toma la primera negativa."""
    neg = [l for l in labels if l != "explicit_affirmation"]
    return neg[0] if neg else labels[0]


def build_pairs(T: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Una fila por turno: mensaje del usuario + respuesta del asistente + reacciones.

    `reaction_ts` = primer instante en que se registró una reacción a esa respuesta.
    El texto de las reacciones se conserva solo para revisar errores (nunca es entrada).
    """
    msg, th = T["messages"], T["thoughts"]
    cols = ["conv_id", "turn", "msg_idx", "timestamp", "content"]
    u = msg.loc[msg.type == "user", ["user_id"] + cols].rename(
        columns={"msg_idx": "user_idx", "timestamp": "user_ts", "content": "user_text"})
    a = msg.loc[msg.type == "assistant", cols].rename(
        columns={"msg_idx": "asst_idx", "timestamp": "asst_ts", "content": "asst_text"})
    pairs = u.merge(a, on=["conv_id", "turn"], how="left")
    t = th[th.kind == "reaction"].sort_values("timestamp")
    g = t.groupby(["conv_id", "turn"]).agg(reaction_labels=("label", list), reaction_ts=("timestamp", "min"),
                                           reaction_texts=("content", list)).reset_index()
    pairs = pairs.merge(g, on=["conv_id", "turn"], how="left")
    for c in ["reaction_labels", "reaction_texts"]:
        pairs[c] = pairs[c].apply(lambda v: v if isinstance(v, list) else [])
    pairs = pairs.merge(T["conversations"], on=["conv_id", "user_id"], how="left")
    return pairs.sort_values(["conv_id", "turn"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Partición 80/20 de usuarios (StratifiedGroupKFold, semilla 42)
# ---------------------------------------------------------------------------
def particion_usuarios(df: pd.DataFrame) -> np.ndarray:
    """'train'/'test' por fila, agrupado por usuario y estratificado por y5 (el 1.er fold de 5 es la prueba).

    Las filas deben venir ordenadas por (conv_id, turn), como las deja `build_pairs`.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, te = next(sgk.split(df, df.y5, df.user_id))
    split = np.full(len(df), "train", dtype=object)
    split[te] = "test"
    return split
