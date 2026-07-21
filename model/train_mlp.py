import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validation.csv"
)

ARTIFACTS_DIR = PROJECT_ROOT / "model" / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "model"

TARGET = "triage_level"
RANDOM_STATE = 42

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

mlp_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    batch_size=64,
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.10,
    n_iter_no_change=20,
    random_state=RANDOM_STATE,
    verbose=False,
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", mlp_model),
    ]
)

# Dar mayor importancia a las clases minoritarias.
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train,
)

print("Entrenando red neuronal MLP...")

try:
    pipeline.fit(
        X_train,
        y_train,
        model__sample_weight=sample_weights,
    )
    balancing_method = "balanced_sample_weights"
except TypeError:
    print(
        "Esta versión de Scikit-Learn no admite sample_weight "
        "en MLPClassifier. Se entrenará sin pesos."
    )
    pipeline.fit(X_train, y_train)
    balancing_method = "none"

predictions = pipeline.predict(X_validation)
probabilities = pipeline.predict_proba(X_validation)

confidence = probabilities.max(axis=1)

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

critical_undertriage = int(
    (
        (y_validation.to_numpy() == 3)
        & (predictions < 3)
    ).sum()
)

undertriage_count = int(
    (predictions < y_validation.to_numpy()).sum()
)

low_confidence_count = int((confidence < 0.60).sum())

trained_model = pipeline.named_steps["model"]

metrics = {
    "model": "MLPClassifier",
    "dataset": "validation",
    "architecture": [64, 32],
    "activation": "relu",
    "solver": "adam",
    "balancing_method": balancing_method,
    "iterations": int(trained_model.n_iter_),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "critical_recall": float(critical_recall),
    "critical_undertriage_count": critical_undertriage,
    "total_undertriage_count": undertriage_count,
    "low_confidence_count": low_confidence_count,
}

joblib.dump(
    pipeline,
    ARTIFACTS_DIR / "mlp_pipeline.joblib",
)

metrics_path = OUTPUT_DIR / "mlp_metrics.json"

metrics_path.write_text(
    json.dumps(metrics, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

report = classification_report(
    y_validation,
    predictions,
    labels=[0, 1, 2, 3],
    target_names=["Baja", "Media", "Alta", "Crítica"],
    output_dict=True,
    zero_division=0,
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "mlp_classification_report.csv",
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
    cmap="Purples",
    xticklabels=["Baja", "Media", "Alta", "Crítica"],
    yticklabels=["Baja", "Media", "Alta", "Crítica"],
)

plt.title("Matriz de confusión — red neuronal MLP")
plt.xlabel("Prioridad predicha")
plt.ylabel("Prioridad real")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mlp_confusion_matrix.png",
    dpi=150,
)

plt.close()

plt.figure(figsize=(8, 5))

plt.plot(trained_model.loss_curve_)
plt.title("Pérdida durante el entrenamiento de la MLP")
plt.xlabel("Iteración")
plt.ylabel("Pérdida")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mlp_loss_curve.png",
    dpi=150,
)

plt.close()

print("\n=== MÉTRICAS DE VALIDACIÓN ===")
print(f"Iteraciones: {trained_model.n_iter_}")
print(f"Método de balanceo: {balancing_method}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"F1 macro: {macro_f1:.4f}")
print(f"F1 ponderado: {weighted_f1:.4f}")
print(f"Recall de críticos: {critical_recall:.4f}")
print(f"Críticos subpriorizados: {critical_undertriage}")
print(f"Subpriorizaciones totales: {undertriage_count}")
print(f"Casos con confianza menor a 0.60: {low_confidence_count}")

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

baseline_metrics_path = (
    OUTPUT_DIR / "baseline_metrics.json"
)

if baseline_metrics_path.exists():
    baseline_metrics = json.loads(
        baseline_metrics_path.read_text(encoding="utf-8")
    )

    print("\n=== COMPARACIÓN CON MODELO BASE ===")

    print(
        "Diferencia en balanced accuracy: "
        f"{balanced_accuracy - baseline_metrics['balanced_accuracy']:+.4f}"
    )

    print(
        "Diferencia en F1 macro: "
        f"{macro_f1 - baseline_metrics['macro_f1']:+.4f}"
    )

    print(
        "Diferencia en recall crítico: "
        f"{critical_recall - baseline_metrics['critical_recall']:+.4f}"
    )

print("\nRed neuronal guardada correctamente.")
