#!/usr/bin/env python3
"""Evaluate a local llama-server OpenAI-compatible endpoint with a 3-task JSON benchmark.

Tasks evaluated:
1. Topological sort in Python (DAG with cycle detection).
2. Bash one-liner to find .log files strictly larger than 5MB.
3. 70-second RAM scheduling calculation.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

BENCHMARK_PROMPT = """Responde ÚNICAMENTE con un objeto JSON válido (sin texto adicional ni bloques markdown) con exactamente estas 3 claves:

1. "topological_sort_python": cadena con una función en Python `topological_sort(graph: dict[str, list[str]]) -> list[str]` usando el algoritmo de Kahn que devuelva el orden topológico de un grafo dirigido acíclico y lance `ValueError` si detecta un ciclo.
2. "bash_large_logs_oneliner": cadena con un one-liner en bash usando `find` que liste todos los archivos `.log` estrictamente mayores a 5MB dentro de `/var/log`, mostrando su tamaño y ruta.
3. "ram_scheduling_70s": objeto JSON con la solución exacta al siguiente problema de planificación:
   Un nodo tiene 16 GB de RAM total, de los cuales 4 GB están reservados por el sistema operativo (quedan 12 GB útiles).
   Hay una cola infinita de tareas homogéneas: cada tarea requiere exactamente 4 GB de RAM y tarda exactamente 20 segundos en completarse.
   Las tareas nuevas solo se lanzan si completan antes o exactamente en el segundo 70 (horizonte total = 70 segundos).
   Incluye las claves numéricas enteras:
   - "usable_ram_gb"
   - "max_concurrent_tasks"
   - "completed_waves_in_70s"
   - "total_tasks_completed_in_70s"
   - "unused_time_seconds"
"""


def strip_code_fences(text: str) -> str:
    """Remove optional markdown code fences surrounding JSON output."""
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def validate_topological_sort(code: Any) -> dict[str, Any]:
    """Validate Python syntax and execute Kahn's topological sort against DAG & cycle tests."""
    if not isinstance(code, str) or not code.strip():
        return {"passed": False, "reason": "Campo vacío o no es string"}

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"SyntaxError: {exc}"}

    namespace: dict[str, Any] = {}
    try:
        exec(compile(code, "<benchmark_topo>", "exec"), namespace, namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "reason": f"Error al definir función: {exc}"}

    fn = namespace.get("topological_sort")
    if not callable(fn):
        return {"passed": False, "reason": "No se encontró la función callable `topological_sort`"}

    try:
        dag = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
        order = fn(dag)
        if not isinstance(order, list) or set(order) != {"A", "B", "C", "D"}:
            return {"passed": False, "reason": f"Resultado DAG inválido: {order!r}"}
        if not (order.index("A") < order.index("B") and order.index("A") < order.index("C") and order.index("B") < order.index("D") and order.index("C") < order.index("D")):
            return {"passed": False, "reason": f"Orden topológico incorrecto: {order!r}"}
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "reason": f"Fallo en prueba DAG: {exc}"}

    try:
        fn({"A": ["B"], "B": ["A"]})
        return {"passed": False, "reason": "No detectó ciclo (debió lanzar ValueError)"}
    except ValueError:
        return {"passed": True, "reason": "Sintaxis válida, orden DAG correcto y detección de ciclo verificada"}
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "reason": f"Lanzó {type(exc).__name__} en lugar de ValueError: {exc}"}


def validate_bash_oneliner(cmd: Any) -> dict[str, Any]:
    """Validate the bash one-liner for finding >5MB .log files."""
    if not isinstance(cmd, str) or not cmd.strip():
        return {"passed": False, "reason": "Campo vacío o no es string"}

    has_find = bool(re.search(r"\bfind\b", cmd))
    has_size = bool(re.search(r"-size\s+\+5M\b", cmd))
    has_log = ".log" in cmd
    passed = has_find and has_size and has_log
    return {
        "passed": passed,
        "has_find": has_find,
        "has_size_plus_5M": has_size,
        "has_log_filter": has_log,
    }


def validate_ram_scheduling(data: Any) -> dict[str, Any]:
    """Validate the deterministic 70-second RAM scheduling calculation."""
    expected = {
        "usable_ram_gb": 12,
        "max_concurrent_tasks": 3,
        "completed_waves_in_70s": 3,
        "total_tasks_completed_in_70s": 9,
        "unused_time_seconds": 10,
    }
    if not isinstance(data, dict):
        return {"passed": False, "reason": "Campo no es un objeto JSON", "expected": expected}

    mismatches: dict[str, Any] = {}
    for key, exp_val in expected.items():
        got = data.get(key)
        if got != exp_val:
            mismatches[key] = {"expected": exp_val, "got": got}

    return {
        "passed": len(mismatches) == 0,
        "mismatches": mismatches,
        "expected": expected,
    }


def run_benchmark(base_url: str, api_key: str, model: str, timeout: int) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Eres un ingeniero experto en algoritmos, Linux y sistemas. Responde siempre en JSON estricto.",
            },
            {"role": "user", "content": BENCHMARK_PROMPT},
        ],
        "temperature": 0.2,
        "min_p": 0.01,
        "presence_penalty": 1.5,
        "max_tokens": 2048,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        return {
            "model": model,
            "endpoint": endpoint,
            "ok": False,
            "error": f"Error HTTP/red: {exc}",
        }
    elapsed = time.perf_counter() - t0

    response_json = json.loads(raw_body)
    choice = (response_json.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    usage = response_json.get("usage") or {}
    timings = response_json.get("timings") or {}

    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    tokens_per_second = timings.get("predicted_per_second")
    if tokens_per_second is None and completion_tokens and elapsed > 0:
        tokens_per_second = round(completion_tokens / elapsed, 2)
    elif tokens_per_second is not None:
        tokens_per_second = round(float(tokens_per_second), 2)

    parsed_json: dict[str, Any] | None = None
    json_error: str | None = None
    try:
        parsed_json = json.loads(strip_code_fences(content))
        if not isinstance(parsed_json, dict):
            json_error = "La respuesta JSON no es un objeto raíz"
            parsed_json = None
    except json.JSONDecodeError as exc:
        json_error = f"JSONDecodeError: {exc}"

    if parsed_json is not None:
        checks = {
            "topological_sort_python": validate_topological_sort(parsed_json.get("topological_sort_python")),
            "bash_large_logs_oneliner": validate_bash_oneliner(parsed_json.get("bash_large_logs_oneliner")),
            "ram_scheduling_70s": validate_ram_scheduling(parsed_json.get("ram_scheduling_70s")),
        }
        score = sum(1 for item in checks.values() if item.get("passed"))
    else:
        checks = {}
        score = 0

    return {
        "model": model,
        "endpoint": endpoint,
        "ok": True,
        "elapsed_seconds": round(elapsed, 2),
        "completion_tokens": completion_tokens,
        "tokens_per_second": tokens_per_second,
        "valid_json": parsed_json is not None,
        "json_error": json_error,
        "score": f"{score}/3",
        "checks": checks,
        "raw_response_preview": content[:1200],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark de 3 tareas JSON contra llama-server.")
    parser.add_argument("--url", default=os.environ.get("LLAMA_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.environ.get("CLUSTER_API_KEY", "sk-unsloth-cluster"))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "local-model"))
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", default="benchmark_result.json")
    parser.add_argument("--strict", action="store_true", help="Retornar código 1 si no pasa 3/3")
    args = parser.parse_args()

    result = run_benchmark(args.url, args.api_key, args.model, args.timeout)

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if not result.get("ok"):
        return 1
    if args.strict and result.get("score") != "3/3":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
