import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "model" / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_evaluation"

TARGET = "triage_level"
LABELS = [0, 1, 2, 3]
LABEL_NAMES = ["Baja", "Media", "Alta", "Crítica"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

test_df = pd.read_csv(TEST_PATH)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

models = {
    "baseline": joblib.load(
        ARTIFACTS_DIR / "baseline_pipeline.joblib"
    ),
    "mlp": joblib.load(
        ARTIFACTS_DIR / "mlp_best_pipeline.joblib"
    ),
}

all_metrics = []
all_predictions = {}

for model_name, pipeline in models.items():
    print(f"\nEvaluando modelo: {model_name}")

    started = time.perf_counter()

    probabilities = pipeline.predict_proba(X_test)

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    classes = pipeline.classes_

    predicted_positions = probabilities.argmax(axis=1)
    predictions = classes[predicted_positions]
    confidence = probabilities.max(axis=1)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
    )

    critical_precision = precision_score(
        y_test,
        predictions,
        labels=[3],
        average=None,
        zero_division=0,
    )[0]

    critical_recall = recall_score(
        y_test,
        predictions,
        labels=[3],
        average=None,
        zero_division=0,
    )[0]

    undertriage = predictions < y_test.to_numpy()

    critical_undertriage = (
        (y_test.to_numpy() == 3)
        & (predictions < 3)
    )

    severe_undertriage = (
        predictions <= (y_test.to_numpy() - 2)
    )

    low_confidence = confidence < 0.60

    metrics = {
        "model": model_name,
        "test_records": len(test_df),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "critical_precision": float(
            critical_precision
        ),
        "critical_recall": float(
            critical_recall
        ),
        "undertriage_count": int(
            undertriage.sum()
        ),
        "critical_undertriage_count": int(
            critical_undertriage.sum()
        ),
        "severe_undertriage_count": int(
            severe_undertriage.sum()
        ),
        "low_confidence_count": int(
            low_confidence.sum()
        ),
        "batch_inference_time_ms": float(
            elapsed_ms
        ),
        "average_inference_time_ms": float(
            elapsed_ms / len(test_df)
        ),
    }

    all_metrics.append(metrics)

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR
        / f"{model_name}_classification_report.csv",
        index=True,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS,
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues" if model_name == "baseline" else "Purples",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
    )

    plt.title(
        f"Matriz de confusión final — {model_name}"
    )
    plt.xlabel("Prioridad predicha")
    plt.ylabel("Prioridad real")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / f"{model_name}_confusion_matrix.png",
        dpi=150,
    )

    plt.close()

    predictions_df = pd.DataFrame({
        "real_triage_level": y_test.to_numpy(),
        "predicted_triage_level": predictions,
        "confidence": confidence,
        "undertriage": undertriage,
        "critical_undertriage": (
            critical_undertriage
        ),
        "severe_undertriage": severe_undertriage,
        "low_confidence": low_confidence,
    })

    for index, priority in enumerate(classes):
        predictions_df[
            f"probability_class_{priority}"
        ] = probabilities[:, index]

    predictions_df.to_csv(
        OUTPUT_DIR
        / f"{model_name}_predictions.csv",
        index=False,
    )

    all_predictions[model_name] = predictions

    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy:.4f}"
    )
    print(f"F1 macro: {macro_f1:.4f}")
    print(
        f"Precision crítica: "
        f"{critical_precision:.4f}"
    )
    print(
        f"Recall crítico: "
        f"{critical_recall:.4f}"
    )
    print(
        f"Subpriorizaciones: "
        f"{undertriage.sum()}"
    )
    print(
        f"Críticos subpriorizados: "
        f"{critical_undertriage.sum()}"
    )
    print(
        f"Subpriorizaciones severas: "
        f"{severe_undertriage.sum()}"
    )
    print(
        f"Tiempo promedio por registro: "
        f"{elapsed_ms / len(test_df):.4f} ms"
    )

metrics_df = pd.DataFrame(all_metrics)

metrics_df.to_csv(
    OUTPUT_DIR / "final_model_comparison.csv",
    index=False,
)

metrics_json = {
    row["model"]: row
    for row in all_metrics
}

(
    OUTPUT_DIR / "final_model_comparison.json"
).write_text(
    json.dumps(
        metrics_json,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

agreement = (
    all_predictions["baseline"]
    == all_predictions["mlp"]
).mean()

print("\n=== COMPARACIÓN FINAL ===")

print(
    metrics_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "critical_precision",
            "critical_recall",
            "undertriage_count",
            "critical_undertriage_count",
            "severe_undertriage_count",
        ]
    ].to_string(index=False)
)

print(
    f"\nConcordancia entre modelos: "
    f"{agreement * 100:.2f}%"
)

print(
    "\nLa evaluación final terminó. "
    "No se deben ajustar los modelos usando estos resultados."
)