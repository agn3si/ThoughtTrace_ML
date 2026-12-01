"""Embeddings congelados de oraciones (MiniLM) por mensaje, con caché en disco.

Son una transformación SIN AJUSTE: el modelo preentrenado no ve etiquetas ni aprende
de otras filas, así que calcularlos una vez para todos los mensajes no produce fuga.
NO se usan como columnas del modelo: solo sirven para (a) similitudes con nombre
(petición↔respuesta, respuesta↔respuesta anterior) y (b) el tema de la tarea (KMeans
ajustado dentro de cada fold, ver `transformadores.TemaTarea`).

Adaptado de `proyectoML-main/src/text.py` (modo "trunc").
"""
from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np
import pandas as pd

from config import CACHE_DIR, SEED

log = logging.getLogger(__name__)

EMB_MODELO = "sentence-transformers/all-MiniLM-L6-v2"
EMB_DIM = 384
RUTA_EMB = CACHE_DIR / "emb_trunc.npy"
RUTA_IDX = CACHE_DIR / "emb_indice.parquet"

_RE_CODE_BLOCK = re.compile(r"```.*?(```|$)", re.S)
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_TABLE_SEP = re.compile(r"(?m)^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_RE_HEADER = re.compile(r"(?m)^\s*#{1,6}\s*")
_RE_BULLET = re.compile(r"(?m)^\s*(?:[-*•+]|\d+[.)])\s+")
_RE_SPACES = re.compile(r"\s+")
_RE_REPETIDO = re.compile(r"(\S)\1{3,}")


def texto_para_embedding(t: str) -> str:
    """Texto natural (conserva mayúsculas) sin código, URLs ni símbolos de markdown."""
    if not isinstance(t, str) or not t.strip():
        return ""
    t = _RE_REPETIDO.sub(r"\1\1\1", unicodedata.normalize("NFKC", t))
    t = _RE_CODE_BLOCK.sub(" [code] ", t)
    t = _RE_MD_LINK.sub(r"\1", t)
    t = _RE_URL.sub(" ", t)
    t = _RE_TABLE_SEP.sub(" ", t)
    t = _RE_HEADER.sub("", t)
    t = _RE_BULLET.sub("", t)
    t = re.sub(r"\*\*|__|[*|>~#`]", " ", t)
    return _RE_SPACES.sub(" ", t).strip()


def embeddings_mensajes(mensajes: pd.DataFrame) -> pd.DataFrame:
    """Embeddings normalizados (L2) indexados por (conv_id, msg_idx). Se calculan una vez."""
    if RUTA_EMB.exists() and RUTA_IDX.exists():
        idx = pd.read_parquet(RUTA_IDX)
        return pd.DataFrame(np.load(RUTA_EMB), index=pd.MultiIndex.from_frame(idx))
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    modelo = SentenceTransformer(EMB_MODELO, device="cpu")
    textos = [texto_para_embedding(t) for t in mensajes.content.tolist()]
    log.info("Embeddings de %d mensajes con %s…", len(textos), EMB_MODELO)
    E = modelo.encode(textos, batch_size=64, show_progress_bar=False, normalize_embeddings=True,
                      convert_to_numpy=True).astype(np.float32)
    E[[not t for t in textos]] = 0.0  # mensajes vacíos → vector cero
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RUTA_EMB, E)
    mensajes[["conv_id", "msg_idx"]].to_parquet(RUTA_IDX, index=False)
    return pd.DataFrame(E, index=pd.MultiIndex.from_frame(mensajes[["conv_id", "msg_idx"]]))


def vectores(emb: pd.DataFrame, conv_ids, msg_idx) -> np.ndarray:
    """Matriz (n, 384) de los mensajes pedidos; −1 o inexistente → vector cero."""
    msg_idx = np.asarray(msg_idx)
    E = emb.reindex(list(zip(conv_ids, msg_idx))).to_numpy(dtype=np.float32)
    E = np.nan_to_num(E)
    E[msg_idx < 0] = 0.0
    return E


def coseno(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    num = (A * B).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
