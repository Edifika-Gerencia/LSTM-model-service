# Edifika-LSTM · Proyección de gastos con IA

Microservicio Python (FastAPI + TensorFlow/Keras) que estima los **egresos mensuales futuros** de un edificio a partir de su historial de gastos. No usa IA generativa y no predice morosidad.

```
Frontend (Proyección IA) → API Gateway :8080 → Report (Java) :8088 → Edifika-LSTM (Python) :8090
                                                                              │
                                              Gateway → Payment :8084  ←──────┘  (lee los gastos con el token del admin)
```

* El frontend **nunca** habla con Python. Report (Java) valida el rol ADMIN y reenvía con una clave interna.
* Python **no accede a ninguna base de datos**: lee los gastos por REST del servicio dueño de la tabla (`Payment`, `GET /api/v1/payments/expenses`) usando el token del administrador, así se respetan el aislamiento de datos y los permisos existentes.

## Auditoría de los datos reales

| Pregunta | Respuesta (verificada en el código y en `edifika_payment`) |
|---|---|
| Servicio / tabla | `Edifika-Microservice-Payment` → tabla `expenses` |
| Fecha / importe | `expense_date` (date) / `amount` (numeric 14,2) |
| Edificio | `building_id` |
| Clasificación | `category` (SALARIES, MAINTENANCE, UTILITIES, CLEANING, SECURITY, INSURANCE, REPAIRS, ADMINISTRATIVE, OTHER) |
| Historial disponible hoy | Solo **datos de prueba** cargados por mí por la API (descripción `[PRUEBA]`): 6 edificios, de 36 a 48 meses, hasta octubre de 2026. No es historial de edificios reales. |

**Conclusión:** el modelo necesita al menos **30 meses consecutivos por edificio** para entrenar y evaluar (ventana de 12 + horizonte de 6 + tramo de prueba), y **12 meses** para predecir. Los datos de prueba permiten probar el pipeline completo, pero **sus resultados no demuestran precisión en edificios reales**. Cuando se acumule historial real, basta pulsar **Reentrenar modelo** (o `python scripts/train.py --token <JWT ADMIN>`). Los sintéticos en memoria (`app/data/synthetic.py`) siguen disponibles para la demostración y las pruebas.

## Preparación de datos (`app/data/preprocessing.py`)

1. Limpieza: se descartan registros sin fecha válida, con importe nulo o ≤ 0, y duplicados por `id`.
2. Agregación: suma por (edificio, mes). El **mes en curso se excluye** por estar incompleto.
3. Meses sin registros: la ausencia **no** se toma como gasto 0 (no se sabe si no hubo gasto o no se registró). Huecos de hasta 2 meses se interpolan; uno mayor corta la serie y se usa el tramo continuo más reciente.
4. `log1p(importe)` (positivos y asimétricos).
5. Z-score **por edificio**, con media/desviación calculadas **solo con los meses de entrenamiento** (sin data leakage; hay una prueba que lo verifica).
6. Características por mes: z-score del log-importe + seno/coseno del mes (estacionalidad).
7. Ventanas móviles de **12 meses → los 6 meses siguientes** (proyección **directa**, sin recursión); nunca se mezclan edificios.
8. El objetivo se expresa respecto al **promedio z de la ventana**; predicción = promedio de la ventana + salida del modelo.

División cronológica por edificio: **70 %** de los meses para entrenar y **30 % más reciente** para evaluar (ningún mes objetivo de prueba cae en el tramo de entrenamiento). Para elegir hiperparámetros se usa una validación cronológica (último 20 % del tramo de entrenamiento); el 30 % de prueba no interviene.

## Modelo

`Input(12×3) → LSTM → Dropout(0.1) → LSTM → Dense(16, relu) → Dense(6)` · pérdida MSE · Adam (clipnorm 1.0) · batch 16 · máx. 150 épocas · EarlyStopping (paciencia 15, restaura mejores pesos) · semilla 42.

Se comparan 3 configuraciones por pérdida de validación: `small` (16/8, lr 1e-3), `medium` (32/16, lr 1e-3), `large` (64/32, lr 5e-4). Con los datos de prueba ganó `small` (val_loss 0.659 vs 0.665 y 0.693).

La proyección a 6 meses es directa (una sola pasada, sin acumular error). El rango probable es una banda aproximada: ±1,96 · RMSE de prueba · √horizonte.

## Resultados (datos de prueba, **no reales**)

6 edificios de prueba, 43 ventanas de evaluación (el 30 % más reciente de cada serie), 6 horizontes cada una; importes en PEN:

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| **LSTM** | **683.99** | **1,173.04** | **0.759** |
| Promedio de 12 meses | 694.70 | 1,188.83 | 0.753 |
| Último valor observado | 842.62 | 1,265.01 | 0.720 |
| Mismo mes del año anterior | 1,048.35 | 1,507.52 | 0.603 |

**Lectura honesta:** el LSTM queda primero, pero por un margen **pequeño** frente al promedio de 12 meses (~1.5 % en MAE) y claro frente al último valor (~19 %). Por horizonte, el LSTM y la mejor línea base están prácticamente empatados (a 6 meses el LSTM es mejor; a 4 y 5 meses, ligeramente peor). Es una evaluación con pocas ventanas y datos generados por mí, así que no es evidencia de precisión real.

Historial de versiones: la primera versión (un edificio, predicción recursiva del cambio mensual) no superaba a las líneas base y producía una proyección casi plana; se cambió a proyección directa y se añadieron más edificios de prueba. La mejora se midió con la misma evaluación, sin ajustar contra el conjunto de prueba.

Limitaciones: pocos datos, ruido, eventos extraordinarios no capturados, estimaciones no garantizadas.

> **Actualización:** entrenar es solo del **superadmin**. Con un solo edificio se necesitan al menos **40 meses** de gastos para entrenar y evaluar. Las cifras y datos de prueba descritos arriba corresponden a datos que ya se eliminaron.

## Instalación

Requiere **Python 3.12** (TensorFlow 2.20 no soporta aún Python 3.14, que es el del sistema) — se usó `uv`:

```powershell
cd Edifika-LSTM
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Variables (en `../.env` compartido o `Edifika-LSTM/.env`; ver `.env.example`): `JWT_SECRET` (el mismo de los servicios Java), `AI_INTERNAL_KEY` (la misma que lee Report), `GATEWAY_URL`. **Nunca se suben al repositorio.**

## Uso

```powershell
# Entrenar (elegir una)
.venv\Scripts\python.exe scripts\train.py --synthetic          # solo prueba técnica
.venv\Scripts\python.exe scripts\train.py --token <JWT ADMIN>  # datos reales
# o desde la pantalla: Finanzas → Proyección IA → Reentrenar modelo

# Iniciar el servicio
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8090
```

`start-all.ps1` lo inicia automáticamente si existe `.venv`. Luego, como administrador: **Finanzas → Proyección IA**.

## API

Interna (requiere cabecera `X-Internal-Key`); la pública es la de Report vía gateway:

| Report (público, solo ADMIN) | Python (interno) | Descripción |
|---|---|---|
| `GET /api/v1/reports/forecast/buildings/{id}?horizon=1..6` | `GET /predictions/buildings/{id}` | Historial + proyección + métricas |
| `GET /api/v1/reports/forecast/demo` | `GET /predictions/demo` | Demostración con serie sintética |
| `GET /api/v1/reports/forecast/model` | `GET /model` | Versión, fecha, arquitectura, métricas |
| `POST /api/v1/reports/forecast/model/train` | `POST /model/train` | Entrenamiento en segundo plano (ADMIN con JWT válido) |
| `GET /api/v1/reports/forecast/model/train/status` | `GET /model/train/status` | Estado del entrenamiento |
| — | `GET /health` | Vida del proceso |

Errores comprensibles: `422 INSUFFICIENT_DATA` (con meses disponibles/requeridos), `503 MODEL_NOT_TRAINED`, `409 TRAINING_IN_PROGRESS`, `403` si no es ADMIN. Los logs no incluyen tokens ni datos de gastos.

## Pruebas

```powershell
.venv\Scripts\python.exe -m pytest -q     # 14 pruebas
```

Cubren: limpieza/duplicados/mes en curso, huecos, ventanas de 12 meses, z-score solo con entrenamiento, entrenamiento y métricas, guardado/carga del modelo, predicción y latencia < 2 s, datos insuficientes, aislamiento por edificio, y seguridad de la API (clave interna y entrenamiento solo ADMIN).

## Estructura

```
app/main.py · api/routes/{health,model,predictions}.py · core/{config,security}.py
data/{extraction,preprocessing,synthetic}.py · models/{lstm_model,predictor}.py
schemas/prediction.py · services/{training_service,prediction_service}.py
scripts/train.py · tests/ · artifacts/ (modelo y metadata.json; no se versionan)
```
