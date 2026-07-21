import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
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

preprocessor_template = ColumnTransformer(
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

configurations = [
    {
        "id": "MLP-01",
        "layers": (64, 32),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": True,
    },
    {
        "id": "MLP-02",
        "layers": (128, 64),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": True,
    },
    {
        "id": "MLP-03",
        "layers": (128, 64, 32),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": True,
    },
    {
        "id": "MLP-04",
        "layers": (64, 64),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": True,
    },
    {
        "id": "MLP-05",
        "layers": (64, 32),
        "alpha": 0.001,
        "learning_rate": 0.001,
        "balanced": True,
    },
    {
        "id": "MLP-06",
        "layers": (64, 32),
        "alpha": 0.0001,
        "learning_rate": 0.0005,
        "balanced": True,
    },
    {
        "id": "MLP-07",
        "layers": (64, 32),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": False,
    },
    {
        "id": "MLP-08",
        "layers": (128, 64),
        "alpha": 0.0001,
        "learning_rate": 0.001,
        "balanced": False,
    },
]

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train,
)

results = []
best_pipeline = None
best_result = None
best_score = float("-inf")

for position, configuration in enumerate(configurations, start=1):
    print(
        f"\nEntrenando {configuration['id']} "
        f"({position}/{len(configurations)})..."
    )

    model = MLPClassifier(
        hidden_layer_sizes=configuration["layers"],
        activation="relu",
        solver="adam",
        alpha=configuration["alpha"],
        batch_size=64,
        learning_rate_init=configuration["learning_rate"],
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=25,
        random_state=RANDOM_STATE,
        verbose=False,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                clone(preprocessor_template),
            ),
            ("model", model),
        ]
    )

    if configuration["balanced"]:
        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights,
        )
    else:
        pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_validation,
        predictions,
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
    )

    critical_recall = recall_score(
        y_validation,
        predictions,
        labels=[3],
        average=None,
        zero_division=0,
    )[0]

    critical_precision = precision_score(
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

    # Puntaje para seleccionar el modelo.
    # Da importancia al rendimiento equilibrado y a los críticos.
    selection_score = (
        0.40 * balanced_accuracy
        + 0.30 * macro_f1
        + 0.30 * critical_recall
    )

    trained_model = pipeline.named_steps["model"]

    result = {
        "configuration": configuration["id"],
        "layers": str(configuration["layers"]),
        "alpha": configuration["alpha"],
        "learning_rate": configuration["learning_rate"],
        "balanced": configuration["balanced"],
        "iterations": trained_model.n_iter_,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "critical_precision": critical_precision,
        "critical_recall": critical_recall,
        "critical_undertriage": critical_undertriage,
        "selection_score": selection_score,
    }

    results.append(result)

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f} | "
        f"F1 macro: {macro_f1:.4f} | "
        f"Recall crítico: {critical_recall:.4f}"
    )

    if selection_score > best_score:
        best_score = selection_score
        best_pipeline = pipeline
        best_result = result

results_df = pd.DataFrame(results).sort_values(
    by="selection_score",
    ascending=False,
)

results_df.to_csv(
    OUTPUT_DIR / "mlp_tuning_results.csv",
    index=False,
)

joblib.dump(
    best_pipeline,
    ARTIFACTS_DIR / "mlp_best_pipeline.joblib",
)

best_metrics_path = (
    OUTPUT_DIR / "mlp_best_metrics.json"
)

best_metrics_path.write_text(
    json.dumps(best_result, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n=== RESULTADOS ORDENADOS ===")

print(
    results_df[
        [
            "configuration",
            "layers",
            "balanced",
            "balanced_accuracy",
            "macro_f1",
            "critical_precision",
            "critical_recall",
            "critical_undertriage",
            "selection_score",
        ]
    ].to_string(index=False)
)

print("\n=== MEJOR CONFIGURACIÓN ===")

for key, value in best_result.items():
    print(f"{key}: {value}")

print(
    "\nModelo guardado en "
    "model/artifacts/mlp_best_pipeline.joblib"
)
