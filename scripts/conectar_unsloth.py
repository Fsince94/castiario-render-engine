#!/usr/bin/env python3
"""Discover worker TryCloudflare endpoints from a GitHub coordination Issue
and connect them to Unsloth Studio (direct API registration + LiteLLM proxy fallback).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODELS = ["GPT-OSS-20B", "Gemma-4-26B-A4B", "Qwen4-35B-A3B"]
TRYCLOUDFLARE_RE = re.compile(r"^https://[a-zA-Z0-9-]+\.trycloudflare\.com/v1/?$")


def fetch_issue_comments(repo: str, issue_number: str, token: str) -> list[dict[str, Any]]:
    """Fetch coordination Issue comments via GitHub REST API (with gh CLI fallback)."""
    if repo and token:
        url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments?per_page=100"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "unsloth-cluster-hub",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)

    proc = subprocess.run(
        ["gh", "issue", "view", str(issue_number), "--json", "comments"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    return data.get("comments", [])


def parse_worker_endpoints(comments: list[dict[str, Any]]) -> dict[str, str]:
    """Extract {modelo: url} entries from JSON comments posted by worker nodes."""
    endpoints: dict[str, str] = {}
    for comment in comments:
        body = (comment.get("body") or "").strip()
        if not body:
            continue
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        modelo = payload.get("modelo")
        url = payload.get("url")
        if isinstance(modelo, str) and isinstance(url, str) and TRYCLOUDFLARE_RE.match(url):
            endpoints[modelo] = url.rstrip("/")
    return endpoints


def verify_endpoint_models(url: str, api_key: str, retries: int = 8, delay: int = 5) -> tuple[bool, str | None, str]:
    """Verify `<url>/models` responds 200 OK and extract the served model ID."""
    models_url = url.rstrip("/") + "/models"
    last_error = ""
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            models_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "unsloth-cluster-hub",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status == 200:
                    data = json.load(resp)
                    models_list = data.get("data") or []
                    remote_id = models_list[0].get("id") if models_list and isinstance(models_list[0], dict) else None
                    return True, remote_id, "online"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        if attempt < retries:
            time.sleep(delay)
    return False, None, f"unreachable ({last_error})"


def wait_for_workers(
    repo: str,
    issue_number: str,
    token: str,
    expected_models: list[str],
    poll_interval: int,
    max_wait: int,
) -> dict[str, str]:
    """Poll the coordination issue until all expected workers publish their tunnel URLs."""
    deadline = time.monotonic() + max_wait
    expected_set = set(expected_models)
    discovered: dict[str, str] = {}

    while time.monotonic() < deadline:
        try:
            comments = fetch_issue_comments(repo, issue_number, token)
            discovered = parse_worker_endpoints(comments)
        except Exception as exc:  # noqa: BLE001
            print(f"[poll] Error leyendo comentarios del Issue #{issue_number}: {exc}", flush=True)

        missing = [m for m in expected_models if m not in discovered]
        print(
            f"[poll] Detectados {len(discovered)}/{len(expected_set)} nodos: {sorted(discovered.keys())}",
            flush=True,
        )
        if not missing:
            return discovered
        time.sleep(poll_interval)

    print(
        f"[poll] Timeout tras {max_wait}s. Continuando con {len(discovered)}/{len(expected_set)} nodos disponibles.",
        flush=True,
    )
    return discovered


def try_register_in_unsloth(
    unsloth_url: str,
    connections: list[dict[str, str]],
) -> tuple[bool, str]:
    """Attempt to register OpenAI-compatible external connections via Unsloth Studio HTTP API."""
    base = unsloth_url.rstrip("/")
    candidate_paths = [
        "/api/connections",
        "/api/v1/connections",
        "/api/settings/connections",
    ]

    # Discover additional connection endpoints from OpenAPI schema if exposed
    try:
        with urllib.request.urlopen(f"{base}/openapi.json", timeout=5) as resp:
            spec = json.load(resp)
            for path in spec.get("paths", {}):
                if "connection" in path.lower() and path not in candidate_paths:
                    candidate_paths.insert(0, path)
    except Exception:  # noqa: BLE001
        pass

    for path in candidate_paths:
        endpoint = base + path
        all_ok = True
        for conn in connections:
            payload = {
                "name": conn["name"],
                "provider": "openai",
                "type": "openai_compatible",
                "base_url": conn["base_url"],
                "api_base": conn["base_url"],
                "api_key": conn["api_key"],
                "enabled": True,
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status not in (200, 201, 204):
                        all_ok = False
                        break
            except Exception:  # noqa: BLE001
                all_ok = False
                break
        if all_ok:
            return True, f"direct-api ({path})"

    return False, "litellm-proxy-fallback"


def start_litellm_proxy(
    verified_nodes: list[dict[str, Any]],
    api_key: str,
    port: int,
    config_path: str = "litellm_config.yaml",
) -> str | None:
    """Write litellm_config.yaml and launch a unified local OpenAI-compatible proxy."""
    litellm_bin = shutil.which("litellm")
    if not litellm_bin:
        print("[litellm] Binario `litellm` no instalado; omitiendo proxy local.", flush=True)
        return None

    lines = ["model_list:"]
    for node in verified_nodes:
        if node["status"] != "online":
            continue
        remote_id = node.get("remote_model_id") or node["modelo"]
        lines.extend(
            [
                f"  - model_name: {node['modelo']}",
                "    litellm_params:",
                f"      model: openai/{remote_id}",
                f"      api_base: {node['url']}",
                f"      api_key: {api_key}",
            ]
        )

    lines.extend(
        [
            "general_settings:",
            f"  master_key: {api_key}",
        ]
    )

    with open(config_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    log_file = open("litellm-proxy.log", "w", encoding="utf-8")  # noqa: SIM115
    proc = subprocess.Popen(
        [litellm_bin, "--config", config_path, "--host", "127.0.0.1", "--port", str(port)],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    with open("litellm.pid", "w", encoding="utf-8") as pid_fh:
        pid_fh.write(str(proc.pid))

    proxy_url = f"http://127.0.0.1:{port}/v1"
    for _ in range(20):
        if proc.poll() is not None:
            print("[litellm] El proxy terminó inesperadamente. Revisar litellm-proxy.log.", flush=True)
            return None
        try:
            req = urllib.request.Request(
                f"{proxy_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[litellm] Proxy unificado activo en {proxy_url} (PID {proc.pid})", flush=True)
                    return proxy_url
        except Exception:  # noqa: BLE001
            time.sleep(1.5)

    print(f"[litellm] Proxy iniciado (PID {proc.pid}) en {proxy_url}", flush=True)
    return proxy_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Conecta nodos TryCloudflare a Unsloth Studio.")
    parser.add_argument("--unsloth-url", default=os.environ.get("UNSLOTH_URL", "http://127.0.0.1:8888"))
    parser.add_argument("--api-key", default=os.environ.get("CLUSTER_API_KEY", "sk-unsloth-cluster"))
    parser.add_argument("--litellm-port", type=int, default=int(os.environ.get("LITELLM_PORT", "8000")))
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("--max-wait", type=int, default=1500)
    parser.add_argument("--output", default="cluster_endpoints.json")
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    issue_number = os.environ.get("ISSUE_NUMBER", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()

    if not issue_number:
        print("ERROR: La variable de entorno ISSUE_NUMBER es obligatoria.", file=sys.stderr)
        return 1

    expected_env = os.environ.get("EXPECTED_MODELS", "").strip()
    expected_models = [m.strip() for m in expected_env.split(",") if m.strip()] if expected_env else DEFAULT_MODELS

    discovered = wait_for_workers(
        repo=repo,
        issue_number=issue_number,
        token=token,
        expected_models=expected_models,
        poll_interval=args.poll_interval,
        max_wait=args.max_wait,
    )

    if not discovered:
        print("ERROR: Ningún nodo trabajador publicó su URL a tiempo.", file=sys.stderr)
        return 1

    verified_nodes: list[dict[str, Any]] = []
    for modelo, url in discovered.items():
        ok, remote_id, status = verify_endpoint_models(url, args.api_key)
        print(f"[verify] {modelo} -> {url} | status={status} | remote_model_id={remote_id}", flush=True)
        verified_nodes.append(
            {
                "modelo": modelo,
                "url": url,
                "status": status,
                "ok": ok,
                "remote_model_id": remote_id,
            }
        )

    online_nodes = [n for n in verified_nodes if n["ok"]]
    if not online_nodes:
        print("ERROR: Ninguno de los endpoints descubiertos respondió 200 OK en /v1/models.", file=sys.stderr)
        return 1

    direct_connections = [
        {"name": n["modelo"], "base_url": n["url"], "api_key": args.api_key}
        for n in online_nodes
    ]
    registered, reg_mode = try_register_in_unsloth(args.unsloth_url, direct_connections)

    litellm_proxy_url = start_litellm_proxy(online_nodes, args.api_key, args.litellm_port)
    if not registered and litellm_proxy_url:
        registered_proxy, proxy_mode = try_register_in_unsloth(
            args.unsloth_url,
            [{"name": "Unsloth-Cluster-LiteLLM", "base_url": litellm_proxy_url, "api_key": args.api_key}],
        )
        if registered_proxy:
            reg_mode = f"litellm-registered ({proxy_mode})"

    summary = {
        "issue_number": issue_number,
        "unsloth_url": args.unsloth_url,
        "unsloth_registration_mode": reg_mode,
        "litellm_proxy_url": litellm_proxy_url,
        "nodes": verified_nodes,
    }

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
