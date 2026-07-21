-- Resumen general para el Entregable 7.
SELECT * FROM operational_summary;

-- Distribución de resultados de comparación.
SELECT comparison_result, COUNT(*) AS cases
FROM triage_audits
GROUP BY comparison_result
ORDER BY comparison_result;

-- Casos con posible subtriaje que requieren revisión.
SELECT case_id, human_triage_level, ai_triage_level, ai_confidence,
       total_processing_time_ms, received_at
FROM triage_audits
WHERE undertriage = TRUE
ORDER BY received_at DESC;

-- Errores por componente.
SELECT component, error_type, COUNT(*) AS occurrences
FROM system_errors
GROUP BY component, error_type
ORDER BY occurrences DESC;

