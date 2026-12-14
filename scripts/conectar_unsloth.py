#!/usr/bin/env python3
"""Discover worker TryCloudflare endpoints from private R2 (or GitHub Issue fallback)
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
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODELS = ["GPT-OSS-20B", "Gemma-4-26B-A4B", "Qwen4-35B-A3B"]
TRYCLOUDFLARE_RE = re.compile(r"^https://[a-zA-Z0-9-]+\.trycloudflare\.com/v1/?$")


def fetch_r2_endpoints(r2_prefix: str, r2_script: str) -> dict[str, str]:
    """List and download worker JSON payloads from private Cloudflare R2."""
    proc = subprocess.run(
        [sys.executable, r2_script, "list", "--prefix", r2_prefix],
        check=True,
        capture_output=True,
        text=True,
    )
    items = json.loads(proc.stdout or "[]")
    keys: list[str] = [
        item["key"]
        for item in items
        if isinstance(item, dict)
        and isinstance(item.get("key"), str)
        and item["key"].endswith(".json")
    ]

    endpoints: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, key in enumerate(keys):
            dest = Path(tmpdir) / f"node_{idx}.json"
            subprocess.run(
                [sys.executable, r2_script, "get", "--key", key, "--dest", str(dest)],
                check=True,
                capture_output=True,
                text=True,
            )
            try:
                payload = json.loads(dest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            modelo = payload.get("modelo")
            url = payload.get("url")
            if isinstance(modelo, str) and isinstance(url, str) and TRYCLOUDFLARE_RE.match(url):
                endpoints[modelo] = url.rstrip("/")
    return endpoints


def fetch_issue_comments(repo: str, issue_number: str, token: str) -> list[dict[str, Any]]:
    """Fetch coordination Issue comments via GitHub REST API (legacy fallback)."""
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
    return False, None, f"unreachable ({type(last_error).__name__ if last_error else 'error'})"


def wait_for_workers(
    source: str,
    r2_prefix: str,
    r2_script: str,
    repo: str,
    issue_number: str,
    token: str,
    expected_models: list[str],
    poll_interval: int,
    max_wait: int,
    grace_after_partial: int = 90,
) -> dict[str, str]:
    """Poll R2 (or Issue fallback) until all expected workers publish their tunnel URLs.

    Once at least one worker is discovered, applies `grace_after_partial` seconds so a
    single slow/failed node never blocks the entire Hub indefinitely.
    """
    deadline = time.monotonic() + max_wait
    partial_deadline: float | None = None
    expected_set = set(expected_models)
    discovered: dict[str, str] = {}

    while time.monotonic() < deadline:
        try:
            if source == "r2":
                discovered = fetch_r2_endpoints(r2_prefix, r2_script)
            else:
                comments = fetch_issue_comments(repo, issue_number, token)
                discovered = parse_worker_endpoints(comments)
        except Exception as exc:  # noqa: BLE001
            print(f"[poll:{source}] Error leyendo nodos: {exc}", flush=True)

        missing = [m for m in expected_models if m not in discovered]
        print(
            f"[poll:{source}] Detectados {len(discovered)}/{len(expected_set)} nodos: {sorted(discovered.keys())}",
            flush=True,
        )
        if not missing:
            return discovered

        if discovered and grace_after_partial > 0:
            if partial_deadline is None:
                partial_deadline = time.monotonic() + grace_after_partial
                print(
                    f"[poll:{source}] Primer nodo listo; esperando máximo {grace_after_partial}s por nodos restantes: {missing}",
                    flush=True,
                )
            elif time.monotonic() >= partial_deadline:
                print(
                    f"[poll:{source}] Ventana de gracia cumplida ({grace_after_partial}s). Continuando con {len(discovered)}/{len(expected_set)} nodos.",
                    flush=True,
                )
                return discovered

        time.sleep(poll_interval)

    print(
        f"[poll:{source}] Timeout tras {max_wait}s. Continuando con {len(discovered)}/{len(expected_set)} nodos disponibles.",
        flush=True,
    )
    return discovered


def try_register_in_unsloth(
    unsloth_url: str,
    connections: list[dict[str, str]],
    auth_token: str = "",
) -> tuple[bool, str]:
    """Attempt to register OpenAI-compatible external connections via Unsloth Studio HTTP API."""
    base = unsloth_url.rstrip("/")
    candidate_paths = [
        "/api/connections",
        "/api/v1/connections",
        "/api/settings/connections",
    ]

    try:
        with urllib.request.urlopen(f"{base}/openapi.json", timeout=5) as resp:
            spec = json.load(resp)
            for path in spec.get("paths", {}):
                if "connection" in path.lower() and path not in candidate_paths:
                    candidate_paths.insert(0, path)
    except Exception:  # noqa: BLE001
        pass

    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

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
                headers=headers,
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
    parser.add_argument("--source", choices=("r2", "issue"), default="r2")
    parser.add_argument("--r2-prefix", default=os.environ.get("R2_CLUSTER_PREFIX", ""))
    parser.add_argument("--r2-script", default="pipeline/r2_storage.py")
    parser.add_argument("--unsloth-url", default=os.environ.get("UNSLOTH_URL", "http://127.0.0.1:8888"))
    parser.add_argument("--api-key", default=os.environ.get("CLUSTER_API_KEY", ""))
    parser.add_argument("--litellm-port", type=int, default=int(os.environ.get("LITELLM_PORT", "8000")))
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("--max-wait", type=int, default=420)
    parser.add_argument("--grace-after-partial", type=int, default=90)
    parser.add_argument("--output", default="cluster_endpoints.json")
    parser.add_argument("--quiet-urls", action="store_true", help="No imprimir URLs reales en stdout")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: CLUSTER_API_KEY es obligatorio.", file=sys.stderr)
        return 1

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    issue_number = os.environ.get("ISSUE_NUMBER", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()

    if args.source == "r2" and not args.r2_prefix:
        print("ERROR: --r2-prefix es obligatorio cuando --source=r2.", file=sys.stderr)
        return 1
    if args.source == "issue" and not issue_number:
        print("ERROR: ISSUE_NUMBER es obligatorio cuando --source=issue.", file=sys.stderr)
        return 1

    expected_env = os.environ.get("EXPECTED_MODELS", "").strip()
    expected_models = [m.strip() for m in expected_env.split(",") if m.strip()] if expected_env else DEFAULT_MODELS

    discovered = wait_for_workers(
        source=args.source,
        r2_prefix=args.r2_prefix,
        r2_script=args.r2_script,
        repo=repo,
        issue_number=issue_number,
        token=token,
        expected_models=expected_models,
        poll_interval=args.poll_interval,
        max_wait=args.max_wait,
        grace_after_partial=args.grace_after_partial,
    )

    if not discovered:
        print("ERROR: Ningún nodo trabajador publicó su URL a tiempo.", file=sys.stderr)
        return 1

    verified_nodes: list[dict[str, Any]] = []
    for modelo, url in discovered.items():
        ok, remote_id, status = verify_endpoint_models(url, args.api_key)
        shown_url = "[masked-trycloudflare-url]" if args.quiet_urls else url
        print(f"[verify] {modelo} -> {shown_url} | status={status} | remote_model_id={remote_id}", flush=True)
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
    registered, reg_mode = try_register_in_unsloth(args.unsloth_url, direct_connections, auth_token=args.api_key)

    litellm_proxy_url = start_litellm_proxy(online_nodes, args.api_key, args.litellm_port)
    if not registered and litellm_proxy_url:
        registered_proxy, proxy_mode = try_register_in_unsloth(
            args.unsloth_url,
            [{"name": "Unsloth-Cluster-LiteLLM", "base_url": litellm_proxy_url, "api_key": args.api_key}],
            auth_token=args.api_key,
        )
        if registered_proxy:
            reg_mode = f"litellm-registered ({proxy_mode})"

    summary = {
        "source": args.source,
        "unsloth_url": args.unsloth_url,
        "unsloth_registration_mode": reg_mode,
        "litellm_proxy_url": litellm_proxy_url,
        "nodes": [
            {
                "modelo": n["modelo"],
                "status": n["status"],
                "ok": n["ok"],
                "remote_model_id": n["remote_model_id"],
                **({} if args.quiet_urls else {"url": n["url"]}),
            }
            for n in verified_nodes
        ],
    }

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
