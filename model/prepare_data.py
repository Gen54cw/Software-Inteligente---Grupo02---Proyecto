import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "synthetic_medical_triage.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
TARGET = "triage_level"
RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

# Primera separación: 80 % entrenamiento y 20 % temporal.
train_df, temporary_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df[TARGET],
)

# Segunda separación: el 20 % temporal se divide en 10 % y 10 %.
validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temporary_df[TARGET],
)

# Verificar que ningún índice aparezca en dos conjuntos.
train_indices = set(train_df.index)
validation_indices = set(validation_df.index)
test_indices = set(test_df.index)

assert train_indices.isdisjoint(validation_indices)
assert train_indices.isdisjoint(test_indices)
assert validation_indices.isdisjoint(test_indices)

assert len(train_df) + len(validation_df) + len(test_df) == len(df)

# Guardar sin conservar el índice original.
train_df.reset_index(drop=True).to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
)

validation_df.reset_index(drop=True).to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
)

test_df.reset_index(drop=True).to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
)


def class_distribution(dataframe):
    counts = dataframe[TARGET].value_counts().sort_index()

    return {
        str(int(priority)): int(quantity)
        for priority, quantity in counts.items()
    }


manifest = {
    "source": INPUT_PATH.name,
    "random_state": RANDOM_STATE,
    "target": TARGET,
    "total_records": len(df),
    "splits": {
        "train": {
            "records": len(train_df),
            "percentage": len(train_df) / len(df),
            "class_distribution": class_distribution(train_df),
        },
        "validation": {
            "records": len(validation_df),
            "percentage": len(validation_df) / len(df),
            "class_distribution": class_distribution(validation_df),
        },
        "test": {
            "records": len(test_df),
            "percentage": len(test_df) / len(df),
            "class_distribution": class_distribution(test_df),
        },
    },
}

manifest_path = OUTPUT_DIR / "split_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("División completada correctamente")
print(f"Entrenamiento: {len(train_df)} registros")
print(f"Validación: {len(validation_df)} registros")
print(f"Prueba: {len(test_df)} registros")

print("\nDistribución de entrenamiento:")
print(train_df[TARGET].value_counts().sort_index())

print("\nDistribución de validación:")
print(validation_df[TARGET].value_counts().sort_index())

print("\nDistribución de prueba:")
print(test_df[TARGET].value_counts().sort_index())

print(f"\nArchivos guardados en: {OUTPUT_DIR}")