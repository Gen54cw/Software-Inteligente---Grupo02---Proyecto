# Workflow de n8n

El archivo `triage_workflow.json` contiene el workflow definitivo exportado de
n8n con el nombre `Medical Triage Workflow`. Está compuesto por nueve nodos y no
incluye contraseñas.

## Importación

1. Levantar el proyecto con `docker compose up --build -d`.
2. Abrir `http://localhost:5678`.
3. Importar `workflows/triage_workflow.json`.
4. Crear una credencial PostgreSQL llamada `Medical Triage PostgreSQL`.
5. Asignarla a `Save Triage Audit` y `Log System Error`.
6. Publicar o activar el workflow.

Parámetros de la credencial:

| Parámetro | Valor |
|---|---|
| Host | `postgres` |
| Puerto | `5432` |
| Base de datos | valor de `POSTGRES_DB` |
| Usuario | valor de `POSTGRES_USER` |
| Contraseña | valor de `POSTGRES_PASSWORD` |

La contraseña se guarda en n8n y nunca en el JSON exportado.

## Nodos

| Orden | Nodo | Responsabilidad |
|---:|---|---|
| 1 | `Receive Triage Request` | Recibe `POST /medical-triage` |
| 2 | `Initialize Request` | Guarda el instante inicial del flujo |
| 3 | `Predict with MLP` | Envía la entrada a FastAPI |
| 4 | `Save Triage Audit` | Inserta o actualiza la auditoría |
| 5 | `Check Undertriage` | Evalúa el campo calculado por PostgreSQL |
| 6 | `Generate Undertriage Alert` | Construye la alerta de revisión |
| 7 | `Return Response` | Devuelve HTTP 200 con el resultado completo |
| 8 | `Log System Error` | Registra errores de validación o predicción |
| 9 | `Return Validation Error` | Devuelve HTTP 422 de forma controlada |

## Direcciones internas y externas

Desde n8n, la API se alcanza mediante:

```text
http://api:8000/predict
```

No debe usarse `localhost:8000` dentro del contenedor porque apuntaría al propio
contenedor de n8n. PostgreSQL se alcanza mediante `postgres:5432`.

Desde Windows, los webhooks son:

```text
Producción: http://localhost:5678/webhook/medical-triage
Prueba:     http://localhost:5678/webhook-test/medical-triage
```

El webhook de producción requiere que el workflow esté publicado. El webhook de
prueba solo queda registrado para una llamada después de seleccionar **Execute
workflow**.

## Comportamiento

### Ruta correcta

La API devuelve la predicción; PostgreSQL calcula `agreement`, `undertriage`,
`overtriage` o `pending`; n8n genera una alerta cuando `undertriage` es verdadero
y devuelve la respuesta al cliente.

### Ruta de error

`Predict with MLP` utiliza la salida de error. Si FastAPI rechaza la entrada o no
puede predecir, n8n registra el evento en `system_errors` y responde HTTP 422 con
`status: rejected`.

El workflow actual no tiene reintentos automáticos configurados.

## Verificación rápida

```powershell
python .\tests\run_operational_tests.py `
    --url "http://127.0.0.1:5678/webhook/medical-triage"
```

Antes de volver a exportar el flujo, guarde todos los cambios y confirme que el
JSON no contiene credenciales ni secretos.
