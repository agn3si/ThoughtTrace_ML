import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import SEED, TABLA_FEATURES  # noqa: E402


@pytest.fixture(scope="session")
def tabla():
    if not TABLA_FEATURES.exists():
        pytest.skip("Falta data/processed/reacciones_features.parquet (correr python proyecto_final.py)")
    df = pd.read_parquet(TABLA_FEATURES)
    # 5 folds agrupados por usuario dentro del entrenamiento 80/20, solo para probar los
    # transformadores por fold (las filas de prueba quedan con fold = -1)
    fold = np.full(len(df), -1)
    tr = np.where(df.split == "train")[0]
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    for k, (_, va) in enumerate(sgk.split(df.iloc[tr], df.y5.iloc[tr], df.user_id.iloc[tr])):
        fold[tr[va]] = k
    df["fold"] = fold
    return df


@pytest.fixture(scope="session")
def tablas_raw():
    from datos import load_tables
    return load_tables()
