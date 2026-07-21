import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = PROJECT_ROOT / "model" / "artifacts"

SOURCE_MODEL = (
    ARTIFACTS_DIR / "mlp_best_pipeline.joblib"
)

FINAL_MODEL = (
    ARTIFACTS_DIR / "triage_model.joblib"
)

BEST_METRICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "model"
    / "mlp_best_metrics.json"
)

FINAL_METRICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "final_evaluation"
    / "final_model_comparison.json"
)

SPLIT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "split_manifest.json"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "synthetic_medical_triage.csv"
)

METADATA_PATH = (
    ARTIFACTS_DIR / "model_metadata.json"
)

MODEL_VERSION = "mlp-v1.0.0"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


if not SOURCE_MODEL.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {SOURCE_MODEL}"
    )

shutil.copy2(SOURCE_MODEL, FINAL_MODEL)

best_validation_metrics = json.loads(
    BEST_METRICS_PATH.read_text(encoding="utf-8")
)

final_metrics = json.loads(
    FINAL_METRICS_PATH.read_text(encoding="utf-8")
)

split_manifest = json.loads(
    SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
)

metadata = {
    "model_name": "Medical Triage MLP",
    "model_version": MODEL_VERSION,
    "framework": "scikit-learn",
    "model_type": "MLPClassifier",
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "artifact": FINAL_MODEL.name,
    "artifact_sha256": sha256_file(FINAL_MODEL),
    "dataset": {
        "name": DATASET_PATH.name,
        "sha256": sha256_file(DATASET_PATH),
        "synthetic": True,
        "total_records": split_manifest[
            "total_records"
        ],
        "split": {
            "train": "80%",
            "validation": "10%",
            "test": "10%",
        },
        "random_state": split_manifest[
            "random_state"
        ],
    },
    "input_features": [
        {
            "name": "age",
            "type": "float",
            "unit": "years",
        },
        {
            "name": "heart_rate",
            "type": "float",
            "unit": "bpm",
        },
        {
            "name": "systolic_blood_pressure",
            "type": "float",
            "unit": "mmHg",
        },
        {
            "name": "oxygen_saturation",
            "type": "float",
            "unit": "percent",
        },
        {
            "name": "body_temperature",
            "type": "float",
            "unit": "celsius",
        },
        {
            "name": "pain_level",
            "type": "integer",
            "range": [0, 10],
        },
        {
            "name": "chronic_disease_count",
            "type": "integer",
            "minimum": 0,
        },
        {
            "name": "previous_er_visits",
            "type": "integer",
            "minimum": 0,
        },
        {
            "name": "arrival_mode",
            "type": "category",
            "values": [
                "walk_in",
                "wheelchair",
                "ambulance",
            ],
        },
    ],
    "classes": {
        "0": "low",
        "1": "medium",
        "2": "high",
        "3": "critical",
    },
    "architecture": {
        "input_processing": (
            "StandardScaler + OneHotEncoder"
        ),
        "hidden_layers": [64, 32],
        "activation": "relu",
        "solver": "adam",
        "alpha": 0.001,
        "class_balancing": (
            "balanced sample weights"
        ),
    },
    "selection": {
        "validation_metrics": (
            best_validation_metrics
        ),
        "selection_rule": (
            "40% balanced accuracy + "
            "30% macro F1 + "
            "30% critical recall"
        ),
    },
    "final_test_metrics": final_metrics["mlp"],
    "confidence_review_threshold": 0.60,
    "limitations": [
        "Entrenado únicamente con datos sintéticos.",
        "No posee validación clínica.",
        "No realiza diagnósticos.",
        "pain_level presenta una relación fuerte con la etiqueta.",
        "Las entradas fuera de distribución requieren revisión.",
        "La decisión final corresponde al personal de salud.",
    ],
}

METADATA_PATH.write_text(
    json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("Modelo final preparado correctamente.")
print(f"Versión: {MODEL_VERSION}")
print(f"Modelo: {FINAL_MODEL}")
print(f"Metadatos: {METADATA_PATH}")
print(
    f"SHA-256 del modelo: "
    f"{metadata['artifact_sha256']}"
)
