# Sistema inteligente de apoyo a la priorización médica

Prototipo académico que analiza datos iniciales de pacientes y sugiere un nivel
de prioridad de atención. El sistema integra una red neuronal MLP, una API local,
automatización con n8n y persistencia en PostgreSQL mediante Docker Compose.

## Funcionalidades

- Recibe datos de triaje mediante un webhook de n8n.
- Valida tipos, campos obligatorios y rangos plausibles en FastAPI.
- Predice prioridad baja, media, alta o crítica con una red neuronal MLP.
- Devuelve probabilidades, confianza y tiempo de inferencia.
- Compara la prioridad humana con la estimada por la IA.
- Detecta posible subtriaje y genera una alerta de revisión.
- Guarda auditorías, tiempos y errores controlados en PostgreSQL.
- Ejecuta pruebas normales, extremas y erróneas de forma repetible.

## Arquitectura

```mermaid
flowchart LR
    C["Cliente local"] -->|"POST :5678/webhook/medical-triage"| N["n8n"]
    N -->|"POST http://api:8000/predict"| A["FastAPI + MLP"]
    A -->|"Prioridad, confianza y probabilidades"| N
    N -->|"Auditorías y errores :5432"| P[("PostgreSQL")]
    N -->|"Posible subtriaje"| R["Alerta y revisión humana"]
```

| Componente | Responsabilidad | Acceso desde Windows |
|---|---|---|
| n8n | Orquestación, comparación, alertas y persistencia | `http://localhost:5678` |
| FastAPI | Validación e inferencia de la MLP | `http://localhost:8000` |
| PostgreSQL | Auditorías, errores y métricas operativas | `localhost:5432` |
| Docker Compose | Red local, arranque, salud y volúmenes | — |

Los puertos se publican únicamente en `127.0.0.1`. Dentro de Docker se utilizan
los nombres de servicio `api`, `postgres` y `n8n`; por eso n8n llama a
`http://api:8000/predict` y no a `localhost:8000`.

## Modelo inteligente

- Implementación: `MLPClassifier` de scikit-learn.
- Preprocesamiento: `StandardScaler` para variables numéricas y
  `OneHotEncoder` para `arrival_mode`.
- Capas ocultas: 64 y 32 neuronas.
- Activación: ReLU.
- Optimizador: Adam.
- Regularización `alpha`: 0.001.
- Balanceo: pesos balanceados por muestra.
- Salida: cuatro clases mediante probabilidades.
- Umbral de revisión por baja confianza: 0.60.

| Nivel | Etiqueta | Significado |
|---:|---|---|
| 0 | `low` | Prioridad baja |
| 1 | `medium` | Prioridad media |
| 2 | `high` | Prioridad alta |
| 3 | `critical` | Prioridad crítica |

El dataset contiene 18 000 registros sintéticos y se dividió de forma
estratificada en 80 % para entrenamiento, 10 % para validación y 10 % para prueba.
El conjunto de prueba se utilizó una sola vez para la evaluación final.

### Resultados finales del modelo

| Métrica sobre 1 800 casos de prueba | MLP |
|---|---:|
| Accuracy | 94.89 % |
| Balanced accuracy | 94.46 % |
| F1 macro | 93.86 % |
| F1 ponderado | 94.89 % |
| Precisión de la clase crítica | 92.47 % |
| Recall de la clase crítica | 96.63 % |
| Críticos subpriorizados | 3 |
| Subpriorizaciones severas | 0 |

Las métricas completas, matrices de confusión y predicciones están en
`outputs/final_evaluation/`.

## Requisitos

- Docker Desktop con Docker Compose.
- Python 3.10 o posterior para entrenamiento y pruebas locales.
- PowerShell para ejecutar los ejemplos de Windows.

Las dependencias exactas de la API están fijadas en `api/requirements.txt`.

## Instalación y ejecución

Desde la raíz del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\api\requirements.txt
Copy-Item .\.env.example .\.env
```

Abra `.env` y reemplace estos valores antes de iniciar:

```dotenv
POSTGRES_PASSWORD=una_contrasena_local_segura
N8N_ENCRYPTION_KEY=una_clave_local_larga_y_aleatoria
```

No publique el archivo `.env` ni incluya datos personales de pacientes.

Levante los servicios:

```powershell
docker compose up --build -d
docker compose ps
```

El estado esperado es:

- `postgres`: `healthy`.
- `api`: `healthy`.
- `n8n`: `Up`.

Compruebe la API:

```powershell
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/model-info | ConvertTo-Json -Depth 10
```

La documentación interactiva está disponible en
`http://localhost:8000/docs`.

## Configuración de n8n

1. Abra `http://localhost:5678`.
2. Importe `workflows/triage_workflow.json`.
3. Cree una credencial PostgreSQL llamada `Medical Triage PostgreSQL` con:
   - Host: `postgres`.
   - Puerto: `5432`.
   - Base de datos: el valor de `POSTGRES_DB`.
   - Usuario: el valor de `POSTGRES_USER`.
   - Contraseña: el valor de `POSTGRES_PASSWORD`.
4. Asigne esa credencial a `Save Triage Audit` y `Log System Error`.
5. Publique o active el workflow.

El flujo contiene nueve nodos y realiza esta secuencia:

```text
Webhook → Inicialización → API MLP → PostgreSQL → comparación
        → alerta de subtriaje o respuesta normal
        ↘ registro y respuesta controlada ante errores
```

Webhook de producción:

```text
POST http://localhost:5678/webhook/medical-triage
```

El webhook de prueba `/webhook-test/medical-triage` solo queda registrado para
una solicitud después de seleccionar **Execute workflow** en n8n.

## Ejemplo de predicción completa

```powershell
$body = @{
    case_id = "DEMO-001"
    age = 52.0
    heart_rate = 92.0
    systolic_blood_pressure = 132.0
    oxygen_saturation = 93.0
    body_temperature = 37.5
    pain_level = 4
    chronic_disease_count = 2
    previous_er_visits = 1
    arrival_mode = "wheelchair"
    human_triage_level = 1
} | ConvertTo-Json

$response = Invoke-RestMethod `
    -Uri "http://localhost:5678/webhook/medical-triage" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body

$response | ConvertTo-Json -Depth 10
```

La respuesta incluye la prioridad estimada, confianza, probabilidades,
comparación con el triaje humano, estado de revisión y alerta.

## Contrato de entrada

| Campo | Tipo | Validación de la API |
|---|---|---|
| `case_id` | Texto | 1–64 caracteres: letras, números, `_`, `-` o `.` |
| `age` | Decimal | 0–120 años |
| `heart_rate` | Decimal | Mayor que 0 y hasta 300 bpm |
| `systolic_blood_pressure` | Decimal | Mayor que 0 y hasta 350 mmHg |
| `oxygen_saturation` | Decimal | 0–100 % |
| `body_temperature` | Decimal | 25–45 °C |
| `pain_level` | Entero | 0–10 |
| `chronic_disease_count` | Entero | Cero o mayor |
| `previous_er_visits` | Entero | Cero o mayor |
| `arrival_mode` | Categoría | `walk_in`, `wheelchair` o `ambulance` |
| `human_triage_level` | Entero o nulo | 0–3 |

Una entrada fuera del rango permitido recibe HTTP 422. Una entrada válida pero
fuera de los rangos observados durante el entrenamiento se marca para revisión.

## Pruebas operativas

Prueba directa de la API:

```powershell
python .\tests\run_operational_tests.py
python .\tests\run_operational_tests.py --repeat 10
```

Prueba integral pasando por n8n:

```powershell
python .\tests\run_operational_tests.py `
    --url "http://127.0.0.1:5678/webhook/medical-triage" `
    --repeat 10
```

La última ejecución integral obtuvo:

| Métrica | Resultado |
|---|---:|
| Casos ejecutados | 70 |
| Casos correctos | 70 |
| Casos fallidos | 0 |
| Latencia promedio extremo a extremo | 61.926 ms |
| Latencia mínima | 37.451 ms |
| Latencia máxima | 109.467 ms |
| Latencia p95 | 97.730 ms |

Los resultados se guardan en `tests/results/operational_results.csv`. Los siete
escenarios base incluyen entradas normales, extremas e inválidas.

## Base de datos y auditoría

Objetos principales:

- `triage_audits`: entradas, predicciones, comparaciones, alertas y tiempos.
- `system_errors`: errores controlados de validación, predicción o integración.
- `operational_summary`: vista con indicadores operativos agregados.

Consultar el resumen:

```powershell
docker compose exec -T postgres `
    psql -U triage_user -d triage_db `
    -c "SELECT * FROM operational_summary;"
```

Consultar las últimas auditorías:

```powershell
docker compose exec -T postgres `
    psql -U triage_user -d triage_db `
    -c "SELECT case_id, human_triage_level, ai_triage_level, comparison_result, undertriage, requires_review, processing_status FROM triage_audits ORDER BY id DESC LIMIT 10;"
```

El volumen `postgres_data` conserva los registros y `n8n_data` conserva la
configuración de n8n después de reiniciar los contenedores.

## Entrenamiento reproducible

El artefacto final ya se encuentra en `model/artifacts/triage_model.joblib`. Para
reproducir todo el proceso desde el CSV original:

```powershell
python .\model\inspect_data.py
python .\model\data_quality_report.py
python .\model\prepare_data.py
python .\model\train_baseline.py
python .\model\train_mlp.py
python .\model\tune_mlp.py
python .\model\evaluate_final.py
python .\model\finalize_model.py
```

No ajuste modelos ni hiperparámetros utilizando los resultados del conjunto de
prueba. Los modelos intermedios se regeneran durante este proceso y no forman
parte de los artefactos finales del repositorio.

## Estructura del proyecto

```text
medical-triage/
├── api/                 # FastAPI, contrato y carga del modelo
├── data/
│   ├── raw/             # Dataset sintético original
│   └── processed/       # División 80/10/10 reproducible
├── database/            # Esquema, triggers, vista y consultas SQL
├── docs/                # Arquitectura, contrato, pruebas y evaluación
├── model/
│   ├── artifacts/       # Modelo final y metadatos verificables
│   └── *.py             # Análisis, entrenamiento y evaluación
├── outputs/
│   ├── eda/             # Análisis exploratorio
│   ├── model/           # Métricas de entrenamiento y selección
│   └── final_evaluation/# Evaluación final sobre el conjunto de prueba
├── tests/               # Casos y pruebas operativas
├── workflows/           # Workflow exportado de n8n
├── docker-compose.yml
└── README.md
```

## Documentos de los entregables

| Entregable | Documento |
|---:|---|
| 1 | `docs/deliverable_1_problem_definition.md` |
| 2 | `docs/deliverable_2_conceptual_design.md` |
| 3 | `docs/deliverable_3_intelligent_module.md` |
| 4 | `docs/deliverable_4_technical_architecture.md` |
| 5 | `docs/deliverable_5_implementation.md` |
| 6 | `docs/deliverable_6_data_and_tests.md` |
| 7 | `docs/deliverable_7_evaluation.md` |

Cada documento está redactado como sección autocontenida para incorporarse al
informe general o utilizarse durante la defensa técnica.

## Limitaciones y uso responsable

- Los datos son sintéticos y pueden reproducir reglas artificiales.
- El modelo no ha sido validado con pacientes ni en un entorno hospitalario.
- `pain_level` presenta una relación fuerte con la etiqueta y debe analizarse
  como posible riesgo de fuga de información o simplificación del generador.
- Una alta confianza estadística no equivale a certeza clínica.
- Los casos de baja confianza o fuera de distribución requieren revisión.
- Una alerta de subtriaje es una recomendación de revisión, no una corrección
  automática de la decisión profesional.
- No deben almacenarse nombres, documentos ni otros identificadores personales.

## Detener el sistema

```powershell
docker compose down
```