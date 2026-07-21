import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validation.csv"
)

ARTIFACTS_DIR = PROJECT_ROOT / "model" / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "model"

TARGET = "triage_level"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

numeric_features = [
    "age",
    "heart_rate",
    "systolic_blood_pressure",
    "oxygen_saturation",
    "body_temperature",
    "pain_level",
    "chronic_disease_count",
    "previous_er_visits",
]

categorical_features = ["arrival_mode"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

baseline_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", baseline_model),
    ]
)

print("Entrenando regresión logística...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_validation)

accuracy = accuracy_score(y_validation, predictions)
balanced_accuracy = balanced_accuracy_score(
    y_validation,
    predictions,
)
macro_f1 = f1_score(
    y_validation,
    predictions,
    average="macro",
)
weighted_f1 = f1_score(
    y_validation,
    predictions,
    average="weighted",
)
critical_recall = recall_score(
    y_validation,
    predictions,
    labels=[3],
    average=None,
    zero_division=0,
)[0]

report = classification_report(
    y_validation,
    predictions,
    labels=[0, 1, 2, 3],
    target_names=["Baja", "Media", "Alta", "Crítica"],
    output_dict=True,
    zero_division=0,
)

metrics = {
    "model": "LogisticRegression",
    "dataset": "validation",
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "critical_recall": float(critical_recall),
}

joblib.dump(
    pipeline,
    ARTIFACTS_DIR / "baseline_pipeline.joblib",
)

metrics_path = OUTPUT_DIR / "baseline_metrics.json"

metrics_path.write_text(
    json.dumps(metrics, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_DIR / "baseline_classification_report.csv",
    index=True,
)

matrix = confusion_matrix(
    y_validation,
    predictions,
    labels=[0, 1, 2, 3],
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Baja", "Media", "Alta", "Crítica"],
    yticklabels=["Baja", "Media", "Alta", "Crítica"],
)

plt.title("Matriz de confusión — modelo base")
plt.xlabel("Prioridad predicha")
plt.ylabel("Prioridad real")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "baseline_confusion_matrix.png",
    dpi=150,
)

plt.close()

print("\n=== MÉTRICAS DE VALIDACIÓN ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"F1 macro: {macro_f1:.4f}")
print(f"F1 ponderado: {weighted_f1:.4f}")
print(f"Recall de críticos: {critical_recall:.4f}")

print("\n=== REPORTE POR CLASE ===")
print(
    classification_report(
        y_validation,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=["Baja", "Media", "Alta", "Crítica"],
        zero_division=0,
    )
)

print("Modelo base guardado correctamente.")
