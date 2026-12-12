#!/usr/bin/env python3
"""Stateless Telegram delivery for rendered artefacts.

Routing
-------
* ``<= 48 MiB`` (reels): multipart ``sendVideo`` with
  ``supports_streaming=true`` and one JPEG thumbnail extracted with ``ffmpeg``.
* ``> 48 MiB`` (course masters): a 6 hour presigned GET URL is minted for the
  master object that is already in private R2, and a compact HTML
  ``sendMessage`` carries job metadata plus a temporary download link.

Secrecy
-------
The bot token, R2 secret key, and every presigned URL are registered as
secrets. They are removed from every message this process prints, including
exception text and ``--json`` output. The download URL only ever travels inside
the Telegram API request body.

Missing credentials produce a clean ``SKIP`` and exit code 0. Pass
``--require-credentials`` to turn that into exit code 1.

``--dry-run`` performs zero network calls and zero writes outside ``/tmp``.
"""

from __future__ import annotations

import argparse
import html
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import urlsplit

try:  # pragma: no cover - exercised through both import styles
    from . import r2_storage
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import r2_storage  # type: ignore[no-redef]

DIRECT_LIMIT_BYTES = 48 * 1024 * 1024
DEFAULT_ENV_FILE = Path.home() / ".config" / "castiario" / "prod.env"
CHUNK_SIZE = 1024 * 1024
USER_AGENT = "castiario-render-engine/1.0"
CREDENTIAL_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_ADMIN_ID", "R2_ENDPOINT",
                   "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")

_BOT_TOKEN_RE = re.compile(r"bot\d{5,}:[A-Za-z0-9_-]{10,}")
_QUERY_RE = re.compile(r"\?[^\s\"'<>]*")
_SECRETS: set[str] = set()


class DeliveryError(RuntimeError):
    """Raised when Telegram or R2 rejects a delivery attempt."""


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #
def register_secret(value: str | None) -> None:
    if value and len(str(value).strip()) >= 6:
        _SECRETS.add(str(value).strip())


def redact(text: object) -> str:
    out = str(text)
    for secret in sorted(_SECRETS, key=len, reverse=True):
        out = out.replace(secret, "<redacted>")
    out = _BOT_TOKEN_RE.sub("bot<redacted>", out)
    out = _QUERY_RE.sub("?<redacted>", out)
    return out


# --------------------------------------------------------------------------- #
# credentials
# --------------------------------------------------------------------------- #
def load_credentials(env_path: Path) -> dict[str, str]:
    """Environment variables win; the dotenv file fills the gaps."""
    from_file = r2_storage.parse_env_file(Path(env_path).expanduser())
    values: dict[str, str] = {}
    for key in CREDENTIAL_KEYS:
        from_env = (os.environ.get(key) or "").strip()
        values[key] = from_env or from_file.get(key, "").strip()
    register_secret(values.get("TELEGRAM_BOT_TOKEN"))
    register_secret(values.get("R2_SECRET_ACCESS_KEY"))
    return values


def credentials_ready(values: dict[str, str]) -> bool:
    return bool(values.get("TELEGRAM_BOT_TOKEN") and values.get("TELEGRAM_ADMIN_ID"))


# --------------------------------------------------------------------------- #
# media metadata
# --------------------------------------------------------------------------- #
def format_duration(seconds: float) -> str:
    total = int(round(seconds or 0))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_size(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def probe_video(video: Path) -> dict:
    """Best effort probe; returns zeros instead of failing the delivery."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration,size:stream=width,height,codec_type",
                "-of", "json", str(video),
            ],
            capture_output=True, text=True, timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        return {"width": 0, "height": 0, "duration_s": 0.0}
    if proc.returncode != 0:
        return {"width": 0, "height": 0, "duration_s": 0.0}
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return {"width": 0, "height": 0, "duration_s": 0.0}

    width = height = 0
    for stream in payload.get("streams") or []:
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            break
    try:
        duration = float((payload.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return {"width": width, "height": height, "duration_s": duration}


def make_thumbnail(video: Path, duration_s: float, workdir: Path) -> Path | None:
    """Extract one JPEG frame; returns ``None`` when ffmpeg is unavailable."""
    moment = min(2.0, duration_s / 3) if duration_s > 0 else 0.0
    target = Path(workdir) / "telegram-thumb.jpg"
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-v", "error",
             "-ss", f"{moment:.3f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "3", str(target)],
            capture_output=True, text=True, timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        return None
    return target


def read_qa_verdict(report_path: Path | None) -> str:
    if report_path is None:
        return "unknown"
    try:
        payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unknown"
    verdict = str(payload.get("verdict") or "").strip().upper()
    return verdict or "unknown"


def plan_route(size_bytes: int) -> str:
    return "direct_video" if size_bytes <= DIRECT_LIMIT_BYTES else "r2_presigned_link"


# --------------------------------------------------------------------------- #
# message bodies
# --------------------------------------------------------------------------- #
def build_caption(job_id: str, engine: str, duration_s: float,
                  width: int, height: int, size_bytes: int, qa_status: str) -> str:
    resolution = f"{width}x{height}" if width and height else "unknown"
    return "\n".join(
        [
            f"🎬 <b>Render complete</b> · <code>{html.escape(job_id)}</code>",
            f"Engine: {html.escape(engine)}",
            f"Duration: {format_duration(duration_s)} · Resolution: {resolution} · "
            f"Size: {format_size(size_bytes)}",
            f"QA: <b>{html.escape(qa_status)}</b>",
        ]
    )


def build_link_message(job_id: str, engine: str, duration_s: float,
                       width: int, height: int, size_bytes: int,
                       qa_status: str, download_url: str, expires_s: int) -> str:
    resolution = f"{width}x{height}" if width and height else "unknown"
    hours = expires_s / 3600
    return "\n".join(
        [
            f"🎬 <b>Render complete</b> · <code>{html.escape(job_id)}</code>",
            f"Engine: {html.escape(engine)}",
            f"Duration: {format_duration(duration_s)} · Resolution: {resolution} · "
            f"Size: {format_size(size_bytes)}",
            f"QA: <b>{html.escape(qa_status)}</b>",
            "",
            f'<a href="{html.escape(download_url, quote=True)}">'
            f"Download master ({hours:g} h link)</a>",
            "<i>The link is temporary and the object stays in private storage.</i>",
        ]
    )


# --------------------------------------------------------------------------- #
# HTTP transports
# --------------------------------------------------------------------------- #
def _connection(parts, timeout: int):
    if parts.scheme == "https":
        return http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout)
    return http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)


def _target(parts) -> str:
    return parts.path + (f"?{parts.query}" if parts.query else "")


def post_json(url: str, payload: dict, timeout: int = 60) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8")
    request = urlrequest.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urlrequest.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urlerror.HTTPError as exc:
        return exc.code, exc.read()
    except urlerror.URLError as exc:
        raise DeliveryError(redact(f"network error: {exc.reason}")) from None


def post_multipart(url: str, fields: dict, file_field: str, file_path: Path,
                   extra_file: tuple | None = None,
                   timeout: int = 1800) -> tuple[int, bytes]:
    """Multipart/form-data POST with streamed file parts and a known length."""
    boundary = "----castiario" + uuid.uuid4().hex
    head_chunks: list[bytes] = []
    for name, value in fields.items():
        head_chunks.append(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
             ).encode("utf-8")
            + str(value).encode("utf-8")
            + b"\r\n"
        )

    file_specs = [(file_field, Path(file_path), "video/mp4")]
    if extra_file:
        extra_name, extra_path, extra_type = extra_file
        file_specs.append((extra_name, Path(extra_path), extra_type))

    file_heads: list[tuple[bytes, Path]] = []
    for name, path, content_type in file_specs:
        header = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{path.name}"\r\nContent-Type: {content_type}\r\n\r\n'
        ).encode("utf-8")
        file_heads.append((header, path))

    closing = f"--{boundary}--\r\n".encode("utf-8")
    total = sum(len(chunk) for chunk in head_chunks)
    total += sum(len(header) + path.stat().st_size + 2 for header, path in file_heads)
    total += len(closing)

    parts = urlsplit(url)
    conn = _connection(parts, timeout)
    try:
        conn.putrequest("POST", _target(parts), skip_accept_encoding=True)
        conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        conn.putheader("Content-Length", str(total))
        conn.putheader("User-Agent", USER_AGENT)
        conn.putheader("Accept", "application/json")
        conn.endheaders()
        for chunk in head_chunks:
            conn.send(chunk)
        for header, path in file_heads:
            conn.send(header)
            with path.open("rb") as handle:
                while True:
                    block = handle.read(CHUNK_SIZE)
                    if not block:
                        break
                    conn.send(block)
            conn.send(b"\r\n")
        conn.send(closing)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _telegram_result(method: str, status: int, body: bytes) -> dict:
    text = body.decode("utf-8", "replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {}
    if status >= 400 or not payload.get("ok"):
        description = payload.get("description") or text[:200] or f"HTTP {status}"
        raise DeliveryError(redact(f"Telegram {method} error (HTTP {status}): {description}"))
    return payload.get("result") or {}


def send_video(token: str, chat_id: str, video: Path, caption: str,
               width: int, height: int, duration_s: float,
               thumbnail: Path | None) -> dict:
    url = f"https://api.telegram.org/bot{token}/sendVideo"
    fields = {
        "chat_id": chat_id,
        "supports_streaming": "true",
        "width": str(width),
        "height": str(height),
        "duration": str(int(round(duration_s or 0))),
        "parse_mode": "HTML",
        "caption": caption,
    }
    extra = ("thumbnail", thumbnail, "image/jpeg") if thumbnail else None
    status, body = post_multipart(url, fields, "video", video, extra_file=extra)
    return _telegram_result("sendVideo", status, body)


def send_message(token: str, chat_id: str, text: str) -> dict:
    payload = {
        "chat_id": chat_id,
        "parse_mode": "HTML",
        "text": text,
        "disable_web_page_preview": True,
    }
    status, body = post_json(f"https://api.telegram.org/bot{token}/sendMessage", payload)
    return _telegram_result("sendMessage", status, body)


# --------------------------------------------------------------------------- #
# delivery
# --------------------------------------------------------------------------- #
def presign_master(credentials: dict[str, str], r2_key: str,
                   expires_s: int) -> str:
    endpoint = credentials.get("R2_ENDPOINT", "")
    bucket = credentials.get("R2_BUCKET", "")
    access_key = credentials.get("R2_ACCESS_KEY_ID", "")
    secret_key = credentials.get("R2_SECRET_ACCESS_KEY", "")
    if not (endpoint and bucket and access_key and secret_key):
        raise DeliveryError("R2 credentials are required for a presigned download link")
    register_secret(secret_key)
    return r2_storage.presign_get_url(
        endpoint, bucket, r2_key, access_key, secret_key, expires=expires_s
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="telegram_notify.py",
        description="Deliver a rendered MP4 to the admin Telegram chat.",
    )
    parser.add_argument("--video", type=Path, required=True, help="MP4 to deliver")
    parser.add_argument("--r2-key", default="",
                        help="already uploaded R2 object key (required above 48 MiB)")
    parser.add_argument("--job-id", default="", help="opaque render job identifier")
    parser.add_argument("--engine", default="hyperframes",
                        help="render engine label (hyperframes or raea)")
    parser.add_argument("--title", default="", help="optional display title")
    parser.add_argument("--qa-report", type=Path, default=None,
                        help="qa_media.py JSON report used for the QA badge")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE,
                        help=f"dotenv file with credentials (default: {DEFAULT_ENV_FILE})")
    parser.add_argument("--presign-expires", type=int, default=6 * 60 * 60,
                        help="presigned link lifetime in seconds (default: 21600)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the delivery plan without any network call")
    parser.add_argument("--require-credentials", action="store_true",
                        help="exit 1 instead of a clean SKIP when credentials are missing")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print one sanitized summary line")
    parser.add_argument("--json", action="store_true", help="print a JSON summary")
    return parser


def emit(result: dict, as_json: bool, ci_quiet: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    route = result.get("route", "")
    if ci_quiet:
        print(
            f"TELEGRAM {result.get('status', '')} route={route} "
            f"size_mb={result.get('size_mb', 0):.2f} "
            f"qa={result.get('qa_status', 'unknown')}"
        )
        if result.get("message"):
            print(result["message"])
        return
    print(f"Telegram route: {route}")
    print(f"Video: {result.get('file', '')} ({result.get('size_mb', 0):.1f} MB)")
    print(f"Job: {result.get('job_id') or 'n/a'} · Engine: {result.get('engine', '')}")
    print(f"QA: {result.get('qa_status', 'unknown')}")
    if result.get("message"):
        print(result["message"])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video = Path(args.video).expanduser()
    if not video.is_file():
        print(f"ERROR  video not found: {video.name}", file=sys.stderr)
        return 2
    video = video.resolve()
    size_bytes = video.stat().st_size
    route = plan_route(size_bytes)
    qa_status = read_qa_verdict(args.qa_report)
    credentials = load_credentials(Path(args.env_file))

    result: dict = {
        "status": "planned" if args.dry_run else "",
        "route": route,
        "file": video.name,
        "job_id": args.job_id,
        "engine": args.engine,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "qa_status": qa_status,
        "credentials_ready": credentials_ready(credentials),
        "delivered": False,
        "message": "",
    }

    if args.dry_run:
        metadata = probe_video(video)
        result["width"] = metadata["width"]
        result["height"] = metadata["height"]
        result["duration_s"] = round(metadata["duration_s"], 3)
        emit(result, args.json, args.ci_quiet)
        return 0

    if not credentials_ready(credentials):
        result["status"] = "skipped"
        result["message"] = (
            "SKIP  Telegram credentials are not configured "
            "(set TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_ID)."
        )
        emit(result, args.json, args.ci_quiet)
        return 1 if args.require_credentials else 0

    token = credentials["TELEGRAM_BOT_TOKEN"]
    chat_id = credentials["TELEGRAM_ADMIN_ID"]
    metadata = probe_video(video)
    width, height = metadata["width"], metadata["height"]
    duration_s = metadata["duration_s"]
    result.update(width=width, height=height, duration_s=round(duration_s, 3))

    try:
        if route == "direct_video":
            caption = build_caption(args.job_id, args.engine, duration_s, width, height,
                                    size_bytes, qa_status)
            with tempfile.TemporaryDirectory(prefix="castiario-telegram-") as workdir:
                thumbnail = make_thumbnail(video, duration_s, Path(workdir))
                send_video(token, chat_id, video, caption, width, height,
                           duration_s, thumbnail)
            result.update(status="sent", delivered=True, transport="sendVideo")
        else:
            if not args.r2_key:
                raise DeliveryError(
                    "--r2-key is required for masters above "
                    f"{format_size(DIRECT_LIMIT_BYTES)}"
                )
            download_url = presign_master(credentials, args.r2_key, args.presign_expires)
            register_secret(download_url)
            message = build_link_message(
                args.job_id, args.engine, duration_s, width, height, size_bytes,
                qa_status, download_url, args.presign_expires,
            )
            send_message(token, chat_id, message)
            result.update(status="sent", delivered=True, transport="sendMessage")
    except (DeliveryError, OSError, http.client.HTTPException) as error:
        result.update(status="failed", message=f"ERROR  {redact(error)}")
        emit(result, args.json, args.ci_quiet)
        return 1

    emit(result, args.json, args.ci_quiet)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
