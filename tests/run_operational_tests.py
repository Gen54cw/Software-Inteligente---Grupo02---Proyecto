"""Ejecuta casos funcionales y mide la latencia del endpoint configurado."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "test_cases.json"
DEFAULT_OUTPUT = ROOT / "results" / "operational_results.csv"
HTTP_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def request_json(url: str, payload: dict, timeout: float) -> tuple[int, dict, float]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with HTTP_OPENER.open(request, timeout=timeout) as response:
            status = response.status
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"raw_response": raw}
    return status, parsed, elapsed_ms


def evaluate(case: dict, status: int, response: dict) -> tuple[bool, str]:
    expected_status = case["expected_http_status"]
    if status != expected_status:
        return False, f"HTTP esperado {expected_status}, obtenido {status}"

    if status != 200:
        return True, "Entrada inválida rechazada correctamente"

    priority = response.get("predicted_triage_level")
    minimum = case.get("expected_priority_min", 0)
    maximum = case.get("expected_priority_max", 3)
    if not isinstance(priority, int) or not minimum <= priority <= maximum:
        return False, f"Prioridad {priority!r} fuera del rango esperado {minimum}-{maximum}"
    return True, "Respuesta compatible con el contrato"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results: list[dict] = []

    for repetition in range(1, args.repeat + 1):
        for case in cases:
            payload = dict(case["payload"])
            if args.repeat > 1:
                payload["case_id"] = f"{payload['case_id']}-R{repetition:03d}"
            try:
                status, response, elapsed_ms = request_json(args.url, payload, args.timeout)
                passed, detail = evaluate(case, status, response)
                error = ""
            except Exception as exc:  # noqa: BLE001 - runner must record infrastructure failures
                status, response, elapsed_ms = 0, {}, 0.0
                passed, detail, error = False, "Fallo de infraestructura", str(exc)

            results.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "case_name": case["name"],
                    "category": case["category"],
                    "repetition": repetition,
                    "case_id": payload["case_id"],
                    "http_status": status,
                    "predicted_triage_level": response.get("predicted_triage_level", ""),
                    "confidence": response.get("confidence", ""),
                    "model_version": response.get("model_version", ""),
                    "total_response_time_ms": round(elapsed_ms, 3),
                    "passed": passed,
                    "detail": detail,
                    "error": error,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    latencies = [row["total_response_time_ms"] for row in results if row["http_status"] > 0]
    passed_count = sum(bool(row["passed"]) for row in results)
    print(f"Casos: {len(results)}")
    print(f"Correctos: {passed_count}")
    print(f"Fallidos: {len(results) - passed_count}")
    if latencies:
        print(f"Latencia promedio: {statistics.mean(latencies):.3f} ms")
        print(f"Latencia mínima: {min(latencies):.3f} ms")
        print(f"Latencia máxima: {max(latencies):.3f} ms")
        print(f"Latencia p95: {percentile(latencies, 0.95):.3f} ms")
    print(f"Resultados: {args.output}")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
