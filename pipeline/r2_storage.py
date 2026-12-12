#!/usr/bin/env python3
"""Dependency-free Cloudflare R2 (S3-compatible) storage client.

The render engine never stores private payloads in Git or in GitHub Artifacts.
Every job artefact moves through a private R2 bucket:

    render-jobs/<job_id>/input.tar.zst
    render-jobs/<job_id>/segments/<scene>.video.mp4
    render-jobs/<job_id>/output/master.mp4
    render-jobs/<job_id>/output/qa-report.json
    render-jobs/<job_id>/output/keyframes/<scene>/...

This module implements just enough of SigV4 to sign ``PUT``/``GET``/``HEAD``/
``DELETE``/``ListObjectsV2`` requests and to mint presigned ``GET`` URLs.

Memory profile
--------------
``put_file`` streams the object in 4 MiB blocks with a fixed ``Content-Length``
and computes the SHA-256 in the same pass over the file, so a 500 MB MP4 never
needs more than ~8 MiB of resident memory. ``get_file`` streams the response to
a ``.part`` file and atomically renames it, so interrupted downloads never leave
a half written artefact behind.

Secrecy
-------
Every exception and log line passes through :func:`redact`, which removes known
secret values and every URL query string (presigned signatures live there).

Usage
-----
    python3 pipeline/r2_storage.py get  --key render-jobs/<id>/input.tar.zst --dest /tmp/in.tar.zst
    python3 pipeline/r2_storage.py put  --file /tmp/master.mp4 --key render-jobs/<id>/output/master.mp4
    python3 pipeline/r2_storage.py head --key render-jobs/<id>/output/master.mp4
    python3 pipeline/r2_storage.py list --prefix render-jobs/<id>/
    python3 pipeline/r2_storage.py delete --key render-jobs/<id>/input.tar.zst
    python3 pipeline/r2_storage.py presign-get --key render-jobs/<id>/output/master.mp4 --expires 21600
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

CHUNK_SIZE = 4 * 1024 * 1024
DEFAULT_ENV_FILE = Path.home() / ".config" / "castiario" / "prod.env"
DEFAULT_REGION = "auto"
SERVICE = "s3"
ALGORITHM = "AWS4-HMAC-SHA256"
UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD"
EMPTY_PAYLOAD_SHA256 = hashlib.sha256(b"").hexdigest()
DEFAULT_PRESIGN_EXPIRES = 6 * 60 * 60
MAX_PRESIGN_EXPIRES = 7 * 24 * 60 * 60

REQUIRED_KEYS = (
    "R2_ENDPOINT",
    "R2_BUCKET",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
)

_QUERY_RE = re.compile(r"\?[^\s\"'<>]*")
_SECRETS: set[str] = set()
_SENSITIVE_NAMES = re.compile(r"(signature|token|secret|credential|password)", re.IGNORECASE)


class R2Error(RuntimeError):
    """A storage failure with secrets and query strings already redacted."""


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #
def register_secret(value: str | None) -> None:
    """Remember a secret so every later message can strip it."""
    if value and len(str(value).strip()) >= 4:
        _SECRETS.add(str(value).strip())


def redact(text: object) -> str:
    """Strip registered secrets and every URL query string from ``text``."""
    out = str(text)
    for secret in sorted(_SECRETS, key=len, reverse=True):
        out = out.replace(secret, "<redacted>")
    out = _QUERY_RE.sub("?<redacted>", out)
    return out


def secret_fingerprint(value: str | None) -> str:
    """Non-reversible identifier for a credential, safe to log."""
    if not value:
        return "none"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# env files
# --------------------------------------------------------------------------- #
def parse_env_file(path: Path | None) -> dict[str, str]:
    """Read ``KEY=VALUE`` pairs from a dotenv style file; missing files are fine."""
    values: dict[str, str] = {}
    if path is None:
        return values
    path = Path(path).expanduser()
    if not path.is_file():
        return values
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def resolve_env(keys: Sequence[str], env_file: Path | None = None) -> dict[str, str]:
    """Environment variables win; an optional dotenv file fills the gaps."""
    values = parse_env_file(env_file if env_file is not None else DEFAULT_ENV_FILE)
    resolved: dict[str, str] = {}
    for key in keys:
        from_env = (os.environ.get(key) or "").strip()
        resolved[key] = from_env or values.get(key, "").strip()
    return resolved


# --------------------------------------------------------------------------- #
# SigV4 primitives
# --------------------------------------------------------------------------- #
def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _amz_dates(now: datetime | None = None) -> tuple[str, str]:
    moment = now or datetime.now(timezone.utc)
    return moment.strftime("%Y%m%dT%H%M%SZ"), moment.strftime("%Y%m%d")


def sigv4_signing_key(secret_key: str, date_stamp: str,
                      region: str = DEFAULT_REGION, service: str = SERVICE) -> bytes:
    """Derive the SigV4 signing key for ``date_stamp`` (``YYYYMMDD``)."""
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def canonical_uri(bucket: str, key: str) -> str:
    """URI encode ``/bucket/key`` the way SigV4 expects.

    An empty key addresses the bucket itself (bucket level listing), which is
    ``/bucket`` and never ``/bucket/``.
    """
    quoted_bucket = urllib.parse.quote(bucket, safe="-_.~")
    quoted_key = urllib.parse.quote(str(key).lstrip("/"), safe="/-_.~")
    if not quoted_key:
        return f"/{quoted_bucket}"
    return f"/{quoted_bucket}/{quoted_key}"


def canonical_query(pairs: Iterable[tuple[str, str]]) -> str:
    """Sort and encode query parameters exactly once."""
    encoded = [
        (
            urllib.parse.quote(str(name), safe="-_.~"),
            urllib.parse.quote(str(value), safe="-_.~"),
        )
        for name, value in pairs
    ]
    encoded.sort(key=lambda item: (item[0], item[1]))
    return "&".join(f"{name}={value}" for name, value in encoded)


def canonical_headers(headers: Mapping[str, str]) -> tuple[str, str]:
    """Return (canonical header block, signed header list)."""
    lowered = {str(name).strip().lower(): " ".join(str(value).split())
               for name, value in headers.items()}
    names = sorted(lowered)
    block = "".join(f"{name}:{lowered[name]}\n" for name in names)
    return block, ";".join(names)


def build_canonical_request(method: str, uri: str, query: str,
                            headers: Mapping[str, str], payload_hash: str) -> str:
    header_block, signed_names = canonical_headers(headers)
    return "\n".join(
        [
            method.upper(),
            uri,
            query,
            header_block,
            signed_names,
            payload_hash,
        ]
    )


@dataclass(frozen=True)
class SigV4Signer:
    """Signs requests and mints presigned URLs for one credential pair."""

    access_key_id: str
    secret_access_key: str
    region: str = DEFAULT_REGION
    service: str = SERVICE

    def __post_init__(self) -> None:
        register_secret(self.secret_access_key)

    def scope(self, date_stamp: str) -> str:
        return f"{date_stamp}/{self.region}/{self.service}/aws4_request"

    def signature(self, string_to_sign: str, date_stamp: str) -> str:
        key = sigv4_signing_key(self.secret_access_key, date_stamp,
                                self.region, self.service)
        return hmac.new(key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    def string_to_sign(self, amz_date: str, scope: str, canonical_request: str) -> str:
        digest = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        return "\n".join([ALGORITHM, amz_date, scope, digest])

    def sign_request(self, method: str, host: str, uri: str,
                     headers: Mapping[str, str], payload_hash: str,
                     query_pairs: Sequence[tuple[str, str]] | None = None,
                     now: datetime | None = None) -> tuple[dict[str, str], str]:
        """Return (headers to send, canonical query string)."""
        amz_date, date_stamp = _amz_dates(now)
        scope = self.scope(date_stamp)
        merged = {str(name).lower(): str(value) for name, value in headers.items()}
        merged["host"] = host
        merged["x-amz-content-sha256"] = payload_hash
        merged["x-amz-date"] = amz_date

        query = canonical_query(query_pairs or [])
        request = build_canonical_request(method, uri, query, merged, payload_hash)
        signature = self.signature(self.string_to_sign(amz_date, scope, request), date_stamp)
        signed_names = ";".join(sorted(merged))
        merged["authorization"] = (
            f"{ALGORITHM} Credential={self.access_key_id}/{scope}, "
            f"SignedHeaders={signed_names}, Signature={signature}"
        )
        return merged, query

    def presign_get(self, scheme: str, host: str, uri: str,
                    expires: int = DEFAULT_PRESIGN_EXPIRES,
                    now: datetime | None = None,
                    extra_pairs: Sequence[tuple[str, str]] | None = None) -> str:
        """Mint a presigned ``GET`` URL for ``uri``."""
        if expires <= 0 or expires > MAX_PRESIGN_EXPIRES:
            raise R2Error(f"presign expiry must be 1..{MAX_PRESIGN_EXPIRES} seconds")
        amz_date, date_stamp = _amz_dates(now)
        scope = self.scope(date_stamp)
        pairs = [
            ("X-Amz-Algorithm", ALGORITHM),
            ("X-Amz-Credential", f"{self.access_key_id}/{scope}"),
            ("X-Amz-Date", amz_date),
            ("X-Amz-Expires", str(int(expires))),
            ("X-Amz-SignedHeaders", "host"),
        ]
        pairs.extend(extra_pairs or [])
        query = canonical_query(pairs)
        request = build_canonical_request("GET", uri, query, {"host": host},
                                          UNSIGNED_PAYLOAD)
        signature = self.signature(self.string_to_sign(amz_date, scope, request), date_stamp)
        return f"{scheme}://{host}{uri}?{query}&X-Amz-Signature={signature}"


def presign_get_url(endpoint: str, bucket: str, key: str,
                    access_key_id: str, secret_access_key: str,
                    expires: int = DEFAULT_PRESIGN_EXPIRES,
                    now: datetime | None = None) -> str:
    """Convenience wrapper used by the Telegram notifier."""
    parts = urllib.parse.urlsplit(endpoint)
    signer = SigV4Signer(access_key_id, secret_access_key)
    base_path = parts.path.rstrip("/")
    return signer.presign_get(
        scheme=parts.scheme or "https",
        host=parts.netloc,
        uri=base_path + canonical_uri(bucket, key),
        expires=expires,
        now=now,
    )


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class R2Config:
    endpoint: str
    bucket: str
    access_key_id: str
    secret_access_key: str

    @classmethod
    def from_env(cls, env_file: Path | None = None,
                 required: bool = True) -> "R2Config":
        values = resolve_env(REQUIRED_KEYS, env_file)
        register_secret(values["R2_SECRET_ACCESS_KEY"])
        register_secret(values["R2_ACCESS_KEY_ID"])
        missing = [key for key in REQUIRED_KEYS if not values[key]]
        if missing:
            if required:
                raise R2Error(
                    "missing R2 credentials: " + ", ".join(missing)
                    + " (set the environment variables or pass --env-file)"
                )
            return cls("", "", "", "")
        return cls(
            endpoint=values["R2_ENDPOINT"].rstrip("/"),
            bucket=values["R2_BUCKET"],
            access_key_id=values["R2_ACCESS_KEY_ID"],
            secret_access_key=values["R2_SECRET_ACCESS_KEY"],
        )

    def describe(self) -> str:
        """Opaque description safe for CI logs."""
        return (
            f"endpoint={self.endpoint} bucket=<redacted> "
            f"key={secret_fingerprint(self.access_key_id)}"
        )


# --------------------------------------------------------------------------- #
# hashing helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> tuple[int, str]:
    """Stream ``path`` and return (size in bytes, hex SHA-256)."""
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(CHUNK_SIZE)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first_text(node: ElementTree.Element, name: str) -> str:
    for child in node.iter():
        if _xml_local_name(child.tag) == name and child.text:
            return child.text.strip()
    return ""


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #
class R2Client:
    """Small streaming R2 client bound to one bucket."""

    def __init__(self, config: R2Config, timeout: int = 120) -> None:
        if not config.endpoint or not config.bucket:
            raise R2Error("R2 client requires an endpoint and a bucket")
        self.config = config
        self.timeout = timeout
        parts = urllib.parse.urlsplit(config.endpoint)
        self.scheme = parts.scheme or "https"
        self.host = parts.netloc or parts.path
        self.base_path = parts.path.rstrip("/")
        self.signer = SigV4Signer(config.access_key_id, config.secret_access_key)

    # -- helpers ---------------------------------------------------------- #
    @classmethod
    def from_env(cls, env_file: Path | None = None,
                 required: bool = True) -> "R2Client":
        config = R2Config.from_env(env_file, required=required)
        if not config.endpoint:
            raise R2Error("R2 credentials are not configured")
        return cls(config)

    def uri(self, key: str) -> str:
        return self.base_path + canonical_uri(self.config.bucket, key)

    def presign(self, key: str, expires: int = DEFAULT_PRESIGN_EXPIRES) -> str:
        return self.signer.presign_get(self.scheme, self.host, self.uri(key), expires=expires)

    def _connection(self, timeout: int | None = None):
        timeout = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, timeout=timeout)
        return http.client.HTTPConnection(self.host, timeout=timeout)

    def _raised(self, method: str, key: str, status: int, body: bytes) -> R2Error:
        code = ""
        message = ""
        if body:
            try:
                root = ElementTree.fromstring(body.decode("utf-8", "replace"))
                code = _first_text(root, "Code")
                message = _first_text(root, "Message")
            except ElementTree.ParseError:
                message = body[:200].decode("utf-8", "replace")
        detail = " ".join(part for part in (code, message) if part).strip() or "no response body"
        return R2Error(redact(f"{method} {key} failed (HTTP {status}): {detail}"))

    def _send(self, method: str, key: str, headers: Mapping[str, str],
              payload_hash: str, body: bytes | None = None,
              query_pairs: Sequence[tuple[str, str]] | None = None,
              timeout: int | None = None) -> tuple[http.client.HTTPResponse, bytes, str]:
        uri = self.uri(key)
        signed, query = self.signer.sign_request(
            method, self.host, uri, headers, payload_hash, query_pairs
        )
        target = uri + (f"?{query}" if query else "")
        conn = self._connection(timeout)
        try:
            conn.putrequest(method, target, skip_host=True, skip_accept_encoding=True)
            for name, value in signed.items():
                conn.putheader(name, value)
            conn.endheaders()
            if body:
                conn.send(body)
            response = conn.getresponse()
            data = response.read()
        finally:
            conn.close()
        if response.status >= 400:
            raise self._raised(method, key, response.status, data)
        return response, data, query

    # -- write ------------------------------------------------------------ #
    def put_file(self, local: Path, key: str,
                 content_type: str = "application/octet-stream",
                 metadata: Mapping[str, str] | None = None,
                 timeout: int = 3600) -> dict:
        """Stream ``local`` to ``key`` with a known length and SHA-256."""
        local = Path(local)
        if not local.is_file():
            raise R2Error(redact(f"local file not found: {local}"))
        size, digest = sha256_file(local)
        headers = {
            "content-type": content_type or "application/octet-stream",
            "content-length": str(size),
        }
        for name, value in (metadata or {}).items():
            headers[f"x-amz-meta-{str(name).lower()}"] = str(value)

        uri = self.uri(key)
        signed, _ = self.signer.sign_request("PUT", self.host, uri, headers, digest)
        conn = self._connection(timeout)
        try:
            conn.putrequest("PUT", uri, skip_host=True, skip_accept_encoding=True)
            for name, value in signed.items():
                conn.putheader(name, value)
            conn.endheaders()
            with local.open("rb") as handle:
                while True:
                    block = handle.read(CHUNK_SIZE)
                    if not block:
                        break
                    conn.send(block)
            response = conn.getresponse()
            data = response.read()
            status = response.status
            etag = (response.getheader("ETag") or "").strip('"')
        finally:
            conn.close()
        if status >= 400:
            raise self._raised("PUT", key, status, data)
        return {"key": key, "size": size, "sha256": digest, "etag": etag}

    def put_bytes(self, data: bytes, key: str,
                  content_type: str = "application/octet-stream",
                  timeout: int = 300) -> dict:
        digest = hashlib.sha256(data).hexdigest()
        headers = {
            "content-type": content_type or "application/octet-stream",
            "content-length": str(len(data)),
        }
        self._send("PUT", key, headers, digest, body=data, timeout=timeout)
        return {"key": key, "size": len(data), "sha256": digest}

    # -- read ------------------------------------------------------------- #
    def get_file(self, key: str, dest: Path, timeout: int = 3600) -> dict:
        """Stream ``key`` into ``dest`` through a ``.part`` file."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        uri = self.uri(key)
        headers = {"content-type": "application/octet-stream"}
        signed, _ = self.signer.sign_request("GET", self.host, uri, headers,
                                             UNSIGNED_PAYLOAD)
        conn = self._connection(timeout)
        written = 0
        digest = hashlib.sha256()
        try:
            conn.putrequest("GET", uri, skip_host=True, skip_accept_encoding=True)
            for name, value in signed.items():
                conn.putheader(name, value)
            conn.endheaders()
            response = conn.getresponse()
            if response.status >= 400:
                body = response.read()
                raise self._raised("GET", key, response.status, body)
            with partial.open("wb") as handle:
                while True:
                    block = response.read(CHUNK_SIZE)
                    if not block:
                        break
                    written += len(block)
                    digest.update(block)
                    handle.write(block)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        finally:
            conn.close()
        os.replace(partial, dest)
        return {"key": key, "size": written, "sha256": digest.hexdigest(), "path": str(dest)}

    def get_bytes(self, key: str, timeout: int = 120) -> bytes:
        _, data, _ = self._send("GET", key, {"content-type": "application/octet-stream"},
                                UNSIGNED_PAYLOAD, timeout=timeout)
        return data

    def head(self, key: str, timeout: int = 60) -> dict | None:
        """Return object metadata, or ``None`` when the key does not exist."""
        uri = self.uri(key)
        headers = {"content-type": "application/octet-stream"}
        signed, _ = self.signer.sign_request("HEAD", self.host, uri, headers,
                                             UNSIGNED_PAYLOAD)
        conn = self._connection(timeout)
        try:
            conn.putrequest("HEAD", uri, skip_host=True, skip_accept_encoding=True)
            for name, value in signed.items():
                conn.putheader(name, value)
            conn.endheaders()
            response = conn.getresponse()
            response.read()
            status = response.status
            if status == 404:
                return None
            if status >= 400:
                raise self._raised("HEAD", key, status, b"")
            meta = {}
            for name, value in response.getheaders():
                lowered = name.lower()
                if lowered.startswith("x-amz-meta-"):
                    meta[lowered[len("x-amz-meta-"):]] = value
            return {
                "key": key,
                "size": int(response.getheader("Content-Length") or 0),
                "etag": (response.getheader("ETag") or "").strip('"'),
                "content_type": response.getheader("Content-Type") or "",
                "last_modified": response.getheader("Last-Modified") or "",
                "metadata": meta,
            }
        finally:
            conn.close()

    def delete(self, key: str, timeout: int = 60) -> None:
        self._send("DELETE", key, {}, EMPTY_PAYLOAD_SHA256, body=b"", timeout=timeout)

    def list_objects(self, prefix: str = "", timeout: int = 120) -> list[dict]:
        """List every object under ``prefix`` (paginated, 1000 keys per page)."""
        results: list[dict] = []
        token = ""
        while True:
            pairs = [("list-type", "2"), ("max-keys", "1000")]
            if prefix:
                pairs.append(("prefix", prefix))
            if token:
                pairs.append(("continuation-token", token))
            _, data, _ = self._send("GET", "", {"content-type": "application/xml"},
                                    UNSIGNED_PAYLOAD, query_pairs=pairs, timeout=timeout)
            try:
                root = ElementTree.fromstring(data.decode("utf-8", "replace"))
            except ElementTree.ParseError as exc:
                raise R2Error(redact(f"list objects returned invalid XML: {exc}")) from None
            for node in root.iter():
                if _xml_local_name(node.tag) != "Contents":
                    continue
                entry = {
                    "key": _first_text(node, "Key"),
                    "size": int(_first_text(node, "Size") or 0),
                    "etag": _first_text(node, "ETag").strip('"'),
                    "last_modified": _first_text(node, "LastModified"),
                }
                if entry["key"]:
                    results.append(entry)
            truncated = _first_text(root, "IsTruncated").lower() == "true"
            token = _first_text(root, "NextContinuationToken")
            if not truncated or not token:
                return results

    def list_keys(self, prefix: str = "") -> list[str]:
        return [entry["key"] for entry in self.list_objects(prefix)]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="r2_storage.py",
        description="Stream files to and from a private Cloudflare R2 bucket.",
    )
    parser.add_argument("--env-file", type=Path, default=None,
                        help=f"dotenv file with R2_* keys (default: {DEFAULT_ENV_FILE})")
    parser.add_argument("--quiet", action="store_true", help="only print errors")
    sub = parser.add_subparsers(dest="command", required=True)

    put = sub.add_parser("put", help="upload a local file")
    put.add_argument("--file", type=Path, required=True)
    put.add_argument("--key", required=True)
    put.add_argument("--content-type", default="application/octet-stream")

    get = sub.add_parser("get", help="download an object")
    get.add_argument("--key", required=True)
    get.add_argument("--dest", type=Path, required=True)

    head = sub.add_parser("head", help="print object metadata as JSON")
    head.add_argument("--key", required=True)

    delete = sub.add_parser("delete", help="delete one object")
    delete.add_argument("--key", required=True)

    listing = sub.add_parser("list", help="list keys under a prefix as JSON")
    listing.add_argument("--prefix", default="")

    presign = sub.add_parser("presign-get", help="print a presigned GET URL")
    presign.add_argument("--key", required=True)
    presign.add_argument("--expires", type=int, default=DEFAULT_PRESIGN_EXPIRES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    client = R2Client.from_env(args.env_file)

    if args.command == "put":
        info = client.put_file(args.file, args.key, content_type=args.content_type)
        if not args.quiet:
            print(f"PUT {args.key} {info['size']} bytes sha256={info['sha256'][:12]}")
        return 0
    if args.command == "get":
        info = client.get_file(args.key, args.dest)
        if not args.quiet:
            print(f"GET {args.key} {info['size']} bytes")
        return 0
    if args.command == "head":
        info = client.head(args.key)
        print(json.dumps(info, indent=2) if info else "MISSING")
        return 0 if info else 3
    if args.command == "delete":
        client.delete(args.key)
        if not args.quiet:
            print(f"DELETE {args.key}")
        return 0
    if args.command == "list":
        print(json.dumps(client.list_objects(args.prefix), indent=2))
        return 0
    if args.command == "presign-get":
        print(client.presign(args.key, expires=args.expires))
        return 0
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except R2Error as error:
        print(f"ERROR {redact(error)}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
