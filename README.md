# ¿Cómo reaccionan las personas a las respuestas de un LLM? — ThoughtTrace

Proyecto final de Aprendizaje Automático (IIMAS, UNAM). Clasificamos la reacción del usuario a cada respuesta del asistente en el dataset **ThoughtTrace** (Jin et al., 2026; `SCAI-JHU/ThoughtTrace`, CC BY 4.0), en tres versiones: **binaria** (satisfecho / insatisfecho), **directa de 5 clases** y **jerárquica** (¿insatisfecho? → ¿qué queja?). Todo se evalúa con **validación cruzada anidada agrupada por usuario** sobre los 971 usuarios. Las entradas son 50 features con nombre (historial, petición, contenido, estilo, alcance, contexto e interacciones) y un bloque de texto TF-IDF → SVD que, dentro de cada fold, entra solo si mejora a la versión sin texto.

**Equipo:** Castrillo Cruz Karen Arlet · Pérez Aguiar Oropeza Gabriel Emiliano · Ramos González Nadia

| Versión | F1 macro (CV anidada) [IC 95%] |
|---|---|
| Directa de 5 clases | 0.334 [0.305, 0.360] |
| Jerárquica | 0.335 [0.301, 0.364] |
| Binaria | 0.638 [0.621, 0.655] |

## Instalación (una sola vez)

Requiere Python 3.11. Desde la carpeta del proyecto:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name reacciones --display-name "Python 3.11 (reacciones)"
```

La instalación toma ~10–15 min (incluye torch para CPU). La primera corrida descarga el modelo de embeddings `all-MiniLM-L6-v2` (~90 MB). El dataset ya viene en `data/raw/ThoughtTrace.jsonl`; si falta, se descarga automáticamente de Hugging Face.

## Cómo correrlo

**1. Script principal** (entrena y guarda todo):

| Comando | Qué hace | Tiempo (CPU) |
|---|---|---|
| `python proyecto_final.py` | Corrida completa desde el JSONL: tabla de features → CV anidada (12 modelos sin y con el bloque de texto) → escalera, permutación, curvas, curva k y SHAP → tablas y figuras | ≈ 90 min (≈ 85 min con `data/cache/`) |
| `python proyecto_final.py --rapido` | Solo regenera tablas y figuras desde `results/` | ≈ 1.5 min |
| `python proyecto_final.py --sin-complementos` | Corrida completa sin escalera, permutación, curvas ni SHAP | ≈ 60 min |
| `python -m pytest tests` | Pruebas de no fuga | < 1 min |

**2. Notebooks**, en orden y con el kernel **"Python 3.11 (reacciones)"**:

1. `notebooks/01_eda_limpieza.ipynb`
2. `notebooks/02_prepro_features.ipynb`
3. `notebooks/03_modelado_evaluacion.ipynb`
4. `notebooks/04_peso_usuario.ipynb`

Los notebooks no entrenan nada: leen lo que dejó el script en `results/`, `reports/` y `data/processed/`. Por eso el script va primero (si esas carpetas ya existen, se pueden ejecutar directamente). Los cuatro tardan ~40 s en total.

**3. Apéndice (`notebooks/apendice/`): solo para leer, no se ejecuta.** Son copias de notebooks de iteraciones anteriores con sus salidas guardadas. Usan código y resultados de sus carpetas originales, que no están aquí. Si se ejecutan, fallan en la primera celda y se pueden perder las salidas guardadas.

| Notebooks | Contenido |
|---|---|
| `A1`–`A7` | Ejemplos, EDA y preprocesamiento de todas las tareas, motivos, usuario conocido, regresión y perfiles |
| `B1`–`B5` | 1.ª iteración de reacciones (Random Forest con TF-IDF/SVD), sensibilidades y selección de variables con RF |
| `C1` | Experimento con información posterior a la reacción (siguiente mensaje del usuario) |

## Reproducibilidad

- Semilla única `SEED = 42` (`src/config.py`).
- En otra computadora, sistema operativo o versión de librerías, las cifras pueden cambiar en el tercer decimal y, en algún fold, elegirse otro modelo si dos estaban casi empatados. En particular, scikit-learn debe ser 1.6.1.

## Reglas contra la fuga de información

1. **CV anidada agrupada por usuario:** ninguna persona aparece a la vez en entrenamiento y evaluación, ni en los folds externos ni en los internos.
2. **Historial por timestamp:** solo cuentan las reacciones registradas antes de la respuesta que se predice.
3. **Nada posterior a la reacción:** ni su texto, ni el siguiente mensaje del usuario, ni el total de turnos, ni `task_summary`/`task_expectation`.
4. **Todo lo que aprende de los datos se ajusta dentro del fold:** imputación, escalado, tasas suavizadas, interacciones, codificación del modelo de lenguaje, temas, vocabulario TF-IDF y SVD, selección de features, decisión de usar el texto, hiperparámetros y regla de decisión.

Cada regla tiene su prueba en `tests/test_no_fuga.py`.

## Estructura

```
proyecto_final.py      script principal
requirements.txt       versiones exactas
configs/config.yaml    versiones del problema, selección, CV anidada, número de permutaciones
src/
  datos.py             carga y verificación del JSONL, partición 80/20 (solo para el análisis descriptivo)
  embeddings.py        MiniLM congelado (dos similitudes y el tema)
  features.py          catálogo y cálculo de las 50 features candidatas y del bloque de texto
  transformadores.py   features que se ajustan dentro de cada fold (incluido TF-IDF → SVD)
  seleccion.py         selección de features (redundancia + estabilidad L1)
  modelos.py           12 modelos con sus rejillas, búsqueda y puntajes fuera de fold
  decision.py          umbral binario y desplazamientos por clase
  experimento.py       una versión del problema dentro de un fold externo
  anidada.py           CV anidada
  complementos.py      escalera, permutación, curvas, curva k y SHAP
  evaluacion.py, resumen.py    métricas e IC por bootstrap de usuarios
  fe_analisis.py, figuras.py, reportes.py    figuras y tablas
tests/                 pruebas de no fuga, reglas de decisión y expresiones regulares
notebooks/             01–04 y apendice/
data/raw/              ThoughtTrace.jsonl
data/processed/, data/cache/, results/, reports/    generados por proyecto_final.py
```
