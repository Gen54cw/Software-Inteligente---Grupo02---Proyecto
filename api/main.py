from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "model"
    / "artifacts"
    / "triage_model.joblib"
)

DEFAULT_METADATA_PATH = (
    PROJECT_ROOT
    / "model"
    / "artifacts"
    / "model_metadata.json"
)

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(DEFAULT_MODEL_PATH),
    )
)

METADATA_PATH = Path(
    os.getenv(
        "MODEL_METADATA_PATH",
        str(DEFAULT_METADATA_PATH),
    )
)

LABELS = {
    0: "low",
    1: "medium",
    2: "high",
    3: "critical",
}

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"No se encontró el modelo: {MODEL_PATH}"
    )

if not METADATA_PATH.exists():
    raise RuntimeError(
        f"No se encontraron los metadatos: "
        f"{METADATA_PATH}"
    )

model_pipeline = joblib.load(MODEL_PATH)

model_metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

MODEL_VERSION = model_metadata["model_version"]

CONFIDENCE_THRESHOLD = model_metadata.get(
    "confidence_review_threshold",
    0.60,
)

app = FastAPI(
    title="Medical Triage Intelligence API",
    version=MODEL_VERSION,
    description=(
        "API académica de apoyo a la priorización médica. "
        "No realiza diagnósticos ni sustituye al personal de salud."
    ),
)


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )

    age: float = Field(ge=0, le=120)

    heart_rate: float = Field(
        gt=0,
        le=300,
    )

    systolic_blood_pressure: float = Field(
        gt=0,
        le=350,
    )

    oxygen_saturation: float = Field(
        ge=0,
        le=100,
    )

    body_temperature: float = Field(
        ge=25,
        le=45,
    )

    pain_level: int = Field(
        ge=0,
        le=10,
    )

    chronic_disease_count: int = Field(
        ge=0,
    )

    previous_er_visits: int = Field(
        ge=0,
    )

    arrival_mode: Literal[
        "walk_in",
        "wheelchair",
        "ambulance",
    ]

    human_triage_level: int | None = Field(
        default=None,
        ge=0,
        le=3,
    )


class TriageResponse(BaseModel):
    case_id: str
    predicted_triage_level: int
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    inference_time_ms: float
    model_version: str
    requires_review: bool
    review_reasons: list[str]
    out_of_distribution_fields: list[str]
    is_stub: bool = False


def detect_out_of_distribution(
    data: TriageRequest,
) -> list[str]:
    fields = []

    # Rangos observados durante el entrenamiento.
    if not 0 <= data.age <= 95:
        fields.append("age")

    if not 33.4 <= data.heart_rate <= 152.3:
        fields.append("heart_rate")

    if not (
        65.8
        <= data.systolic_blood_pressure
        <= 219.7
    ):
        fields.append(
            "systolic_blood_pressure"
        )

    if not (
        79.5
        <= data.oxygen_saturation
        <= 100
    ):
        fields.append("oxygen_saturation")

    if not (
        34.47
        <= data.body_temperature
        <= 41.13
    ):
        fields.append("body_temperature")

    # El dataset no contiene dolor igual a cero.
    if not 1 <= data.pain_level <= 10:
        fields.append("pain_level")

    if not (
        0
        <= data.chronic_disease_count
        <= 10
    ):
        fields.append(
            "chronic_disease_count"
        )

    if not (
        0
        <= data.previous_er_visits
        <= 11
    ):
        fields.append("previous_er_visits")

    return fields


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": MODEL_VERSION,
        "is_stub": False,
    }


@app.get("/model-info")
def model_info() -> dict[str, object]:
    return {
        "model_name": model_metadata[
            "model_name"
        ],
        "model_version": MODEL_VERSION,
        "model_type": model_metadata[
            "model_type"
        ],
        "classes": model_metadata[
            "classes"
        ],
        "architecture": model_metadata[
            "architecture"
        ],
        "confidence_review_threshold": (
            CONFIDENCE_THRESHOLD
        ),
        "limitations": model_metadata[
            "limitations"
        ],
        "artifact_sha256": model_metadata[
            "artifact_sha256"
        ],
        "is_stub": False,
    }


@app.post(
    "/predict",
    response_model=TriageResponse,
)
def predict(
    data: TriageRequest,
) -> TriageResponse:
    input_record = pd.DataFrame(
        [
            {
                "age": data.age,
                "heart_rate": data.heart_rate,
                "systolic_blood_pressure": (
                    data.systolic_blood_pressure
                ),
                "oxygen_saturation": (
                    data.oxygen_saturation
                ),
                "body_temperature": (
                    data.body_temperature
                ),
                "pain_level": data.pain_level,
                "chronic_disease_count": (
                    data.chronic_disease_count
                ),
                "previous_er_visits": (
                    data.previous_er_visits
                ),
                "arrival_mode": (
                    data.arrival_mode
                ),
            }
        ]
    )

    started = time.perf_counter()

    try:
        probabilities_array = (
            model_pipeline.predict_proba(
                input_record
            )[0]
        )

        classes = model_pipeline.classes_

        predicted_position = int(
            probabilities_array.argmax()
        )

        predicted_level = int(
            classes[predicted_position]
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "No fue posible ejecutar "
                "la predicción."
            ),
        ) from exc

    inference_time_ms = (
        time.perf_counter() - started
    ) * 1000

    confidence = float(
        probabilities_array[
            predicted_position
        ]
    )

    probabilities = {
        LABELS[int(priority)]: round(
            float(probability),
            6,
        )
        for priority, probability in zip(
            classes,
            probabilities_array,
        )
    }

    out_of_distribution_fields = (
        detect_out_of_distribution(data)
    )

    review_reasons = []

    if confidence < CONFIDENCE_THRESHOLD:
        review_reasons.append(
            "low_model_confidence"
        )

    if out_of_distribution_fields:
        review_reasons.append(
            "out_of_distribution_input"
        )

    requires_review = bool(review_reasons)

    return TriageResponse(
        case_id=data.case_id,
        predicted_triage_level=(
            predicted_level
        ),
        predicted_label=LABELS[
            predicted_level
        ],
        confidence=round(confidence, 6),
        probabilities=probabilities,
        inference_time_ms=round(
            inference_time_ms,
            3,
        ),
        model_version=MODEL_VERSION,
        requires_review=requires_review,
        review_reasons=review_reasons,
        out_of_distribution_fields=(
            out_of_distribution_fields
        ),
        is_stub=False,
    )