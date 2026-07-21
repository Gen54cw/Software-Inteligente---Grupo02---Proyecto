from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_medical_triage.csv"

df = pd.read_csv(DATASET_PATH)

print("\n=== DIMENSIONES ===")
print(f"Filas: {df.shape[0]}")
print(f"Columnas: {df.shape[1]}")

print("\n=== COLUMNAS ===")
print(df.columns.tolist())

print("\n=== PRIMEROS REGISTROS ===")
print(df.head())

print("\n=== TIPOS DE DATOS ===")
print(df.dtypes)

print("\n=== VALORES FALTANTES ===")
print(df.isna().sum())

print("\n=== DUPLICADOS ===")
print(df.duplicated().sum())

print("\n=== DISTRIBUCIÓN DE PRIORIDADES ===")
print(df["triage_level"].value_counts().sort_index())

print("\n=== PORCENTAJES DE PRIORIDAD ===")
print(
    df["triage_level"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)