from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_medical_triage.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "eda" / "data_quality_report.txt"

df = pd.read_csv(DATASET_PATH)

numeric_columns = [
    "age",
    "heart_rate",
    "systolic_blood_pressure",
    "oxygen_saturation",
    "body_temperature",
    "pain_level",
    "chronic_disease_count",
    "previous_er_visits",
]

lines = []

lines.append("REPORTE INICIAL DE CALIDAD DEL DATASET")
lines.append("=" * 60)

lines.append("\n1. ESTRUCTURA")
lines.append(f"Registros: {len(df)}")
lines.append(f"Columnas: {len(df.columns)}")
lines.append(f"Valores faltantes: {int(df.isna().sum().sum())}")
lines.append(f"Filas duplicadas: {int(df.duplicated().sum())}")

lines.append("\n2. RANGOS OBSERVADOS")

ranges = df[numeric_columns].agg(["min", "mean", "median", "max"]).T
lines.append(ranges.round(2).to_string())

lines.append("\n3. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO")

class_distribution = pd.DataFrame({
    "cantidad": df["triage_level"].value_counts().sort_index(),
    "porcentaje": (
        df["triage_level"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    ),
})

lines.append(class_distribution.to_string())

majority = class_distribution["cantidad"].max()
minority = class_distribution["cantidad"].min()
imbalance_ratio = majority / minority

lines.append(
    f"\nRelación entre clase mayoritaria y minoritaria: "
    f"{imbalance_ratio:.2f} a 1"
)

lines.append("\n4. CORRELACIÓN CON TRIAGE_LEVEL")

correlations = (
    df[numeric_columns + ["triage_level"]]
    .corr()["triage_level"]
    .drop("triage_level")
    .sort_values(key=abs, ascending=False)
)

lines.append(correlations.round(4).to_string())

lines.append("\n5. RELACIÓN ENTRE DOLOR Y PRIORIDAD")

pain_table = pd.crosstab(
    df["pain_level"],
    df["triage_level"],
)

lines.append(pain_table.to_string())

lines.append("\n6. FORMA DE LLEGADA POR PRIORIDAD")

arrival_table = pd.crosstab(
    df["arrival_mode"],
    df["triage_level"],
    normalize="columns",
).mul(100).round(2)

lines.append(arrival_table.to_string())

lines.append("\n7. COMPROBACIONES ESPECIALES")

checks = {
    "Edad igual a cero": int((df["age"] == 0).sum()),
    "Edad menor de un año": int((df["age"] < 1).sum()),
    "Saturación mayor de 100": int(
        (df["oxygen_saturation"] > 100).sum()
    ),
    "Saturación menor de 80": int(
        (df["oxygen_saturation"] < 80).sum()
    ),
    "Dolor igual a cero": int((df["pain_level"] == 0).sum()),
    "Dolor fuera de 0-10": int(
        (~df["pain_level"].between(0, 10)).sum()
    ),
    "Temperatura fuera de 25-45": int(
        (~df["body_temperature"].between(25, 45)).sum()
    ),
    "Categoría de llegada desconocida": int(
        (
            ~df["arrival_mode"].isin(
                ["walk_in", "wheelchair", "ambulance"]
            )
        ).sum()
    ),
}

for name, value in checks.items():
    lines.append(f"{name}: {value}")

lines.append("\n8. RIESGOS IDENTIFICADOS")

lines.append(
    "- El dataset está desbalanceado: los casos críticos son minoritarios."
)
lines.append(
    "- pain_level tiene una relación muy fuerte con triage_level."
)
lines.append(
    "- El modelo podría aprender atajos propios del generador sintético."
)
lines.append(
    "- No existen valores faltantes, por lo que deben crearse pruebas "
    "específicas con datos incompletos."
)
lines.append(
    "- El valor pain_level=0 no aparece en el entrenamiento."
)
lines.append(
    "- Las métricas obtenidas solo demostrarán rendimiento sobre datos "
    "sintéticos, no validez clínica."
)

report = "\n".join(lines)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(report, encoding="utf-8")

print(report)
print(f"\nReporte guardado en: {OUTPUT_PATH}")
