"""Semilla única, rutas y carga de la configuración (configs/config.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml

SEED = 42
N_BOOT = 1000
N_JOBS = 8

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "ThoughtTrace.jsonl"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figuras"
TAB_DIR = REPORTS_DIR / "tablas"
CONFIGS_DIR = ROOT / "configs"

# Tabla de features (una fila por respuesta del asistente con reacción anotada)
TABLA_FEATURES = PROCESSED_DIR / "reacciones_features.parquet"

# Dataset en Hugging Face (se descarga solo si falta data/raw/ThoughtTrace.jsonl)
HF_REPO = "SCAI-JHU/ThoughtTrace"
HF_FILE = "ThoughtTrace.jsonl"
CONTEOS_ESPERADOS = {"conversations": 2155, "messages": 17058, "thoughts": 10174}


def cargar_config(nombre: str = "config.yaml") -> dict:
    return yaml.safe_load((CONFIGS_DIR / nombre).read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    for d in [PROCESSED_DIR, CACHE_DIR, RESULTS_DIR, FIG_DIR, TAB_DIR]:
        d.mkdir(parents=True, exist_ok=True)
