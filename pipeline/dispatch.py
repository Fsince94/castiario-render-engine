#!/usr/bin/env python3
"""Local dispatcher for the public render engine.

Four subcommands::

    dispatch.py course <module-dir> [--scenes s1,s2] [--reuse-job <id>]
    dispatch.py reel   <reel-dir>   [--quality high]
    dispatch.py pull   <job-id> --dest <dir>
    dispatch.py cleanup <job-id>

``course`` and ``reel`` pack the minimum source set, upload it to private R2 at
``render-jobs/<job_id>/input.<ext>`` and trigger the matching GitHub Actions
workflow. Nothing private enters Git or GitHub Artifacts.

Packing hygiene: rendered segments, masters, ``__pycache__``, ``.hyperframes``,
``node_modules``, ``.git``, and the reel ``out/`` folder are always excluded.
Absolute ``media`` symlinks are normalised to relative ``assets``, and a legacy
``SFX_DIR`` reference is satisfied by bundling the SFX kit under
``reel/_ci_sfx/earshot-film-kit``.

``pull`` and ``cleanup`` talk to R2 only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

try:  # pragma: no cover - exercised through both import styles
    from . import ci_job, r2_storage
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ci_job  # type: ignore[no-redef]
    import r2_storage  # type: ignore[no-redef]

DEFAULT_REPO = os.environ.get("CASTIARIO_RENDER_REPO", "Fsince94/castiario-render-engine")
DEFAULT_REF = "main"
DEFAULT_API = "https://api.github.com"
COURSE_WORKFLOW = "render-course.yml"
REEL_WORKFLOW = "render-reel.yml"
GITHUB_ENV_FILE = Path.home() / ".config" / "castiario" / "github.env"
MIB = 1024 * 1024

COURSE_SKIP_DIRS = {
    "renders", "__pycache__", ".hyperframes", "node_modules", ".git",
    ".pytest_cache", ".venv", "venv", ".idea",
}
COURSE_SKIP_SUFFIXES = {".mp4", ".pyc", ".pyo", ".tar.zst", ".tar.gz", ".part"}
COURSE_SKIP_NAMES = {".DS_Store", "Thumbs.db"}

REEL_SKIP_DIRS = {
    "out", "__pycache__", "node_modules", ".git", ".raea", ".hyperframes",
    ".pytest_cache", "_ci_sfx", ".venv",
}
REEL_SKIP_SUFFIXES = {".mp4", ".pyc", ".pyo", ".tar.zst", ".tar.gz", ".part"}
REEL_SKIP_NAMES = {"staged-container.json", ".DS_Store", "media"}

CI_SFX_ARCNAME = "reel/_ci_sfx/earshot-film-kit"


class DispatchError(RuntimeError):
    """A user facing dispatch failure."""


# --------------------------------------------------------------------------- #
# bundles
# --------------------------------------------------------------------------- #
def bundle_suffix(path: Path) -> str:
    for suffix in ci_job.ARCHIVE_SUFFIXES:
        if str(path).endswith(suffix):
            return suffix
    return ".tar.zst"


def bundle_ext(path: Path) -> str:
    """Return the archive extension without the leading dot."""
    return bundle_suffix(path).lstrip(".")


def entries_size(entries: list[tuple[str, Path]]) -> int:
    total = 0
    for _, path in entries:
        try:
            total += Path(path).stat().st_size
        except OSError:
            continue
    return total


def _skipped(rel: Path, skip_dirs: set[str], skip_suffixes: set[str],
             skip_names: set[str]) -> bool:
    if any(part in skip_dirs for part in rel.parts[:-1]):
        return True
    if rel.name in skip_names:
        return True
    if rel.suffix.lower() in skip_suffixes:
        return True
    return False


def build_course_file_list(module_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(archive path, source path)`` pairs for a course module."""
    module_dir = Path(module_dir).expanduser().resolve()
    if not module_dir.is_dir():
        raise DispatchError("module directory not found")
    manifest = ci_job.load_manifest(module_dir)
    prod_dir = Path(manifest["_prod_dir"])
    hf_dir = next(
        (candidate for candidate in (prod_dir / "proyecto-hyperframes",
                                     module_dir / "proyecto-hyperframes")
         if candidate.is_dir()),
        None,
    )
    if hf_dir is None:
        raise DispatchError("proyecto-hyperframes directory not found")

    entries: list[tuple[str, Path]] = []
    for path in sorted(module_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(module_dir)
        if _skipped(relative, COURSE_SKIP_DIRS, COURSE_SKIP_SUFFIXES,
                    COURSE_SKIP_NAMES):
            continue
        entries.append((f"module/{relative.as_posix()}", path))
    if not entries:
        raise DispatchError("module directory has no packable files")
    return entries


def _walk_with_symlinks(base: Path):
    """Yield regular files under ``base``, following symlinks without cycles."""
    visited: set[str] = set()
    for root, dirnames, filenames in os.walk(base, followlinks=True):
        real_root = os.path.realpath(root)
        if real_root in visited:
            dirnames[:] = []
            continue
        visited.add(real_root)
        dirnames[:] = sorted(d for d in dirnames if d not in REEL_SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(root) / name


def build_reel_file_list(reel_dir: Path,
                         sfx_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Return ``(archive path, source path)`` pairs for a reel project."""
    reel_dir = Path(reel_dir).expanduser().resolve()
    if not reel_dir.is_dir():
        raise DispatchError("reel directory not found")
    if not (reel_dir / "edit.tsx").is_file():
        raise DispatchError("edit.tsx not found in the reel directory")

    entries: list[tuple[str, Path]] = []
    for path in _walk_with_symlinks(reel_dir):
        try:
            relative = path.relative_to(reel_dir)
        except ValueError:
            continue
        if _skipped(relative, REEL_SKIP_DIRS, REEL_SKIP_SUFFIXES, REEL_SKIP_NAMES):
            continue
        entries.append((f"reel/{relative.as_posix()}", path))

    mix_path = reel_dir / "mix_audio.py"
    if mix_path.is_file():
        kit = detect_sfx_kit(reel_dir, sfx_dir, mix_path.read_text(encoding="utf-8"))
        if kit is not None:
            for path in sorted(kit.rglob("*")):
                if path.is_file():
                    relative = path.relative_to(kit).as_posix()
                    entries.append((f"{CI_SFX_ARCNAME}/{relative}", path))

    if not entries:
        raise DispatchError("reel directory has no packable files")
    return entries


def detect_sfx_kit(reel_dir: Path, explicit: Path | None = None,
                   mix_text: str = "") -> Path | None:
    """Locate an SFX kit referenced by a legacy ``mix_audio.py``."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    candidates.append(Path(reel_dir) / "_ci_sfx" / "earshot-film-kit")
    env_value = os.environ.get("CASTIARIO_SFX_DIR")
    if env_value:
        candidates.extend([Path(env_value).expanduser(),
                           Path(env_value).expanduser() / "earshot-film-kit"])
    match = re.search(r'^SFX_DIR\s*=\s*Path\((?P<value>.+)\)\s*$', mix_text, re.MULTILINE)
    if match:
        raw = match.group("value").strip().strip("\"'")
        if raw:
            candidates.append(Path(raw).expanduser())
    candidates.append(Path.home() / "Audio" / "castiario-sfx" / "earshot-film-kit")
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate.resolve()
    return None


def media_symlink_status(reel_dir: Path) -> str:
    """Describe what :func:`normalize_media_symlink` would do, read only."""
    reel_dir = Path(reel_dir)
    media = reel_dir / "media"
    assets = reel_dir / "assets"
    if not assets.is_dir():
        return "skipped:no-assets"
    if media.is_symlink():
        target = os.readlink(media)
        if not os.path.isabs(target):
            return "already-relative"
        if Path(target).resolve() == assets.resolve():
            return "would-normalize:media->assets"
        return "kept:external-target"
    if not media.exists():
        return "would-create:media->assets"
    return "skipped:not-a-symlink"


def normalize_media_symlink(reel_dir: Path, apply: bool = True) -> str:
    """Rewrite an absolute ``media`` symlink as the relative ``assets`` one."""
    reel_dir = Path(reel_dir)
    if not apply:
        return media_symlink_status(reel_dir)
    media = reel_dir / "media"
    assets = reel_dir / "assets"
    if not assets.is_dir():
        return "skipped:no-assets"
    if media.is_symlink():
        target = os.readlink(media)
        if not os.path.isabs(target):
            return "already-relative"
        if Path(target).resolve() == assets.resolve():
            media.unlink()
            media.symlink_to("assets", target_is_directory=True)
            return "normalized:media->assets"
        return "kept:external-target"
    if not media.exists():
        media.symlink_to("assets", target_is_directory=True)
        return "created:media->assets"
    return "skipped:not-a-symlink"


def pack_bundle(entries: list[tuple[str, Path]], out_path: Path) -> Path:
    """Write ``entries`` to ``out_path``; fall back to ``.tar.gz`` without zstd."""
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = bundle_suffix(out_path)
    if suffix == ".tar.zst" and shutil.which("zstd") is None:
        out_path = Path(str(out_path)[: -len(".tar.zst")] + ".tar.gz")
        suffix = ".tar.gz"

    if suffix == ".tar.gz":
        with tarfile.open(out_path, "w:gz") as tar:
            for arcname, source in entries:
                tar.add(str(source), arcname=arcname, recursive=False)
        return out_path

    with tempfile.TemporaryDirectory(prefix="castiario-pack-") as tmp_dir:
        tar_path = Path(tmp_dir) / "bundle.tar"
        with tarfile.open(tar_path, "w") as tar:
            for arcname, source in entries:
                tar.add(str(source), arcname=arcname, recursive=False)
        proc = subprocess.run(
            ["zstd", "-q", "-3", "-T0", "-o", str(out_path), str(tar_path)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip()[:200]
            raise DispatchError(f"zstd failed: {detail}")
    return out_path


# --------------------------------------------------------------------------- #
# identifiers and remote calls
# --------------------------------------------------------------------------- #
def make_job_id(kind: str) -> str:
    """Opaque, collision resistant job identifier (no titles, no slugs)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{kind}-{stamp}-{secrets.token_hex(3)}"


def load_github_token(env_file: Path | None = None) -> str:
    path = Path(env_file) if env_file else GITHUB_ENV_FILE
    values = r2_storage.resolve_env(("GITHUB_TOKEN", "GH_TOKEN"), path)
    token = values.get("GITHUB_TOKEN") or values.get("GH_TOKEN")
    if not token and env_file is None and shutil.which("gh"):
        proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            token = proc.stdout.strip()
    if not token:
        raise DispatchError(
            "GITHUB_TOKEN is not configured (set the environment variable, "
            f"log in with 'gh auth login', or add it to {path})"
        )
    r2_storage.register_secret(token)
    return token


def dispatch_workflow(repo: str, workflow: str, ref: str, inputs: dict,
                      token: str, api: str = DEFAULT_API) -> None:
    """Trigger ``workflow`` on ``repo`` through ``workflow_dispatch``."""
    url = f"{api.rstrip('/')}/repos/{repo}/actions/workflows/{workflow}/dispatches"
    body = json.dumps({"ref": ref, "inputs": {k: str(v) for k, v in inputs.items()}})
    request = urllib.request.Request(
        url,
        data=body.encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "castiario-render-engine/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status not in (201, 204):
                raise DispatchError(
                    f"GitHub dispatch returned HTTP {response.status} for {workflow}"
                )
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace")
        raise DispatchError(r2_storage.redact(
            f"GitHub dispatch failed (HTTP {exc.code}) for {workflow}: {detail}"
        )) from None
    except urllib.error.URLError as exc:
        raise DispatchError(r2_storage.redact(
            f"GitHub dispatch network error: {exc.reason}"
        )) from None


# --------------------------------------------------------------------------- #
# course / reel commands
# --------------------------------------------------------------------------- #
def _print_plan(kind: str, job_id: str, scenes: list[str],
                entries: list[tuple[str, Path]], bundle: Path,
                workflow: str, repo: str, ref: str) -> None:
    size = entries_size(entries)
    print(f"job_id      {job_id}")
    print(f"workflow    {workflow} ({repo}@{ref})")
    print(f"scenes      {len(scenes)}: {', '.join(scenes) if scenes else 'all'}")
    print(f"bundle      {bundle.name}  {len(entries)} files  {size / MIB:.2f} MiB")
    print(f"r2 key      render-jobs/{job_id}/input.{bundle_ext(bundle)}")


def command_course(args: argparse.Namespace) -> int:
    module_dir = Path(args.module_dir).expanduser().resolve()
    ci_job.load_manifest(module_dir)  # validates the module layout
    scenes = ci_job.plan_course(module_dir, args.scenes or "", args.reuse_job)["scenes"]
    entries = build_course_file_list(module_dir)
    job_id = args.job_id or make_job_id("course")
    bundle = Path(args.pack_only) if args.pack_only else (
        Path(tempfile.gettempdir()) / f"castiario-{job_id}.tar.zst")

    if args.dry_run:
        _print_plan("course", job_id, scenes, entries, bundle,
                    COURSE_WORKFLOW, args.repo, args.ref)
        print("dry-run     no upload, no dispatch")
        return 0

    packed = pack_bundle(entries, bundle)
    if args.pack_only:
        print(f"bundle      {packed}  {packed.stat().st_size / MIB:.2f} MiB")
        print(f"entries     {len(entries)}")
        print(f"scenes      {', '.join(scenes)}")
        return 0

    client = r2_storage.R2Client.from_env(args.env_file)
    key = f"render-jobs/{job_id}/input.{bundle_ext(packed)}"
    info = client.put_file(packed, key, content_type="application/octet-stream")
    token = load_github_token(args.github_env_file)
    dispatch_workflow(
        args.repo, COURSE_WORKFLOW, args.ref,
        {
            "job_id": job_id,
            "archive_ext": bundle_ext(packed),
            "scenes": ",".join(scenes) if args.scenes else "",
            "reuse_job": args.reuse_job or "",
            "quality": args.quality,
            "send_telegram": "false" if args.no_telegram else "true",
        },
        token,
    )
    _print_plan("course", job_id, scenes, entries, packed,
                COURSE_WORKFLOW, args.repo, args.ref)
    print(f"uploaded    {info['size'] / MIB:.2f} MiB sha256={info['sha256'][:12]}")
    print(f"pull        python3 pipeline/dispatch.py pull {job_id} --dest renders/{job_id}")
    print(f"cleanup     python3 pipeline/dispatch.py cleanup {job_id}")
    return 0


def command_reel(args: argparse.Namespace) -> int:
    reel_dir = Path(args.reel_dir).expanduser().resolve()
    if not (reel_dir / "edit.tsx").is_file():
        raise DispatchError("edit.tsx not found in the reel directory")
    media_action = normalize_media_symlink(
        reel_dir, apply=not (args.dry_run or args.pack_only))
    entries = build_reel_file_list(reel_dir, args.sfx_dir)
    job_id = args.job_id or make_job_id("reel")
    bundle = Path(args.pack_only) if args.pack_only else (
        Path(tempfile.gettempdir()) / f"castiario-{job_id}.tar.zst")
    sfx_bundled = any(arc.startswith(CI_SFX_ARCNAME) for arc, _ in entries)

    if args.dry_run:
        _print_plan("reel", job_id, ["reel"], entries, bundle,
                    REEL_WORKFLOW, args.repo, args.ref)
        print(f"media       {media_action}")
        print(f"sfx kit     {'bundled' if sfx_bundled else 'not needed'}")
        print("dry-run     no upload, no dispatch")
        return 0

    packed = pack_bundle(entries, bundle)
    if args.pack_only:
        print(f"bundle      {packed}  {packed.stat().st_size / MIB:.2f} MiB")
        print(f"entries     {len(entries)}")
        print(f"media       {media_action}")
        print(f"sfx kit     {'bundled' if sfx_bundled else 'not needed'}")
        return 0

    client = r2_storage.R2Client.from_env(args.env_file)
    key = f"render-jobs/{job_id}/input.{bundle_ext(packed)}"
    info = client.put_file(packed, key, content_type="application/octet-stream")
    token = load_github_token(args.github_env_file)
    dispatch_workflow(
        args.repo, REEL_WORKFLOW, args.ref,
        {
            "job_id": job_id,
            "archive_ext": bundle_ext(packed),
            "quality": args.quality,
            "skip_check": "true" if args.skip_check else "false",
            "send_telegram": "false" if args.no_telegram else "true",
        },
        token,
    )
    _print_plan("reel", job_id, ["reel"], entries, packed,
                REEL_WORKFLOW, args.repo, args.ref)
    print(f"media       {media_action}")
    print(f"sfx kit     {'bundled' if sfx_bundled else 'not needed'}")
    print(f"uploaded    {info['size'] / MIB:.2f} MiB sha256={info['sha256'][:12]}")
    print(f"pull        python3 pipeline/dispatch.py pull {job_id} --dest renders/{job_id}")
    print(f"cleanup     python3 pipeline/dispatch.py cleanup {job_id}")
    return 0


# --------------------------------------------------------------------------- #
# pull / cleanup
# --------------------------------------------------------------------------- #
def command_pull(args: argparse.Namespace) -> int:
    client = r2_storage.R2Client.from_env(args.env_file)
    dest = Path(args.dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    base = f"render-jobs/{args.job_id}/output"

    master_key = f"{base}/master.mp4"
    if client.head(master_key) is None:
        raise DispatchError(f"master.mp4 not found for job {args.job_id}")
    info = client.get_file(master_key, dest / "master.mp4")
    print(f"master      {dest / 'master.mp4'}  {info['size'] / MIB:.2f} MiB")

    if args.include_report:
        report_key = f"{base}/qa-report.json"
        if client.head(report_key) is not None:
            client.get_file(report_key, dest / "qa-report.json")
            print(f"report      {dest / 'qa-report.json'}")
        else:
            print("report      missing")

    if args.include_keyframes:
        prefix = f"{base}/keyframes/"
        objects = client.list_objects(prefix)
        if not objects:
            print("keyframes   missing")
        for entry in objects:
            relative = entry["key"][len(prefix):]
            target = dest / "keyframes" / relative
            client.get_file(entry["key"], target)
        print(f"keyframes   {len(objects)} files")
    return 0


def command_cleanup(args: argparse.Namespace) -> int:
    client = r2_storage.R2Client.from_env(args.env_file)
    prefix = f"render-jobs/{args.job_id}/"
    objects = client.list_objects(prefix)
    for entry in objects:
        client.delete(entry["key"])
    print(f"cleanup     {len(objects)} objects removed")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-file", type=Path, default=None,
                        help="dotenv file with R2_* credentials")
    parser.add_argument("--github-env-file", type=Path, default=None,
                        help=f"dotenv file with GITHUB_TOKEN (default: {GITHUB_ENV_FILE})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dispatch.py",
        description="Pack, upload and dispatch render jobs to GitHub Actions.",
    )
    parser.add_argument("--repo", default=os.environ.get("CASTIARIO_RENDER_REPO", DEFAULT_REPO),
                        help=f"GitHub repository (default: {DEFAULT_REPO})")
    parser.add_argument("--ref", default=DEFAULT_REF, help="git ref to run (default: main)")
    sub = parser.add_subparsers(dest="command", required=True)

    course = sub.add_parser("course", help="dispatch a course module render")
    course.add_argument("module_dir", type=Path)
    course.add_argument("--scenes", default="", help="comma separated scene subset")
    course.add_argument("--reuse-job", default="", help="previous job ID to reuse segments")
    course.add_argument("--quality", default="delivery",
                        choices=("draft", "looks", "delivery", "standard", "high"))
    course.add_argument("--job-id", default="", help="explicit job ID (default: generated)")
    course.add_argument("--pack-only", default="", help="write the bundle and stop")
    course.add_argument("--dry-run", action="store_true", help="plan only, no network")
    course.add_argument("--no-telegram", action="store_true")
    course.add_argument("--repo", default=argparse.SUPPRESS,
                        help="GitHub repository (overrides the global flag)")
    course.add_argument("--ref", default=argparse.SUPPRESS,
                        help="git ref (overrides the global flag)")
    _common(course)

    reel = sub.add_parser("reel", help="dispatch a reel render")
    reel.add_argument("reel_dir", type=Path)
    reel.add_argument("--quality", default="high", choices=("draft", "high", "master"))
    reel.add_argument("--sfx-dir", type=Path, default=None,
                      help="SFX kit to bundle for a legacy mix_audio.py")
    reel.add_argument("--skip-check", action="store_true")
    reel.add_argument("--job-id", default="", help="explicit job ID (default: generated)")
    reel.add_argument("--pack-only", default="", help="write the bundle and stop")
    reel.add_argument("--dry-run", action="store_true", help="plan only, no network")
    reel.add_argument("--no-telegram", action="store_true")
    reel.add_argument("--repo", default=argparse.SUPPRESS,
                      help="GitHub repository (overrides the global flag)")
    reel.add_argument("--ref", default=argparse.SUPPRESS,
                      help="git ref (overrides the global flag)")
    _common(reel)

    pull = sub.add_parser("pull", help="download finished artefacts from R2")
    pull.add_argument("job_id")
    pull.add_argument("--dest", type=Path, required=True)
    pull.add_argument("--include-keyframes", action="store_true")
    pull.add_argument("--include-report", action="store_true")
    _common(pull)

    cleanup = sub.add_parser("cleanup", help="delete every object of a job")
    cleanup.add_argument("job_id")
    _common(cleanup)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.repo = getattr(args, "repo", None) or os.environ.get(
        "CASTIARIO_RENDER_REPO", DEFAULT_REPO)
    args.ref = getattr(args, "ref", None) or DEFAULT_REF
    if args.command == "course":
        return command_course(args)
    if args.command == "reel":
        return command_reel(args)
    if args.command == "pull":
        return command_pull(args)
    if args.command == "cleanup":
        return command_cleanup(args)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (DispatchError, ci_job.CiJobError, r2_storage.R2Error) as error:
        print(f"ERROR  {r2_storage.redact(error)}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
