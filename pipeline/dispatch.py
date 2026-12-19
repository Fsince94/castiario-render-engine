#!/usr/bin/env python3
"""Local dispatcher for the public render engine.

Six subcommands::

    dispatch.py course   <module-dir> [--scenes s1,s2] [--reuse-job <id>]
    dispatch.py reel     <reel-dir>   [--quality high]
    dispatch.py carousel <carousel-dir> [--frames N]
    dispatch.py story    <story-dir>  [--source-video <mp4>]
    dispatch.py pull     <job-id> --dest <dir>
    dispatch.py cleanup  <job-id>

``course``, ``reel``, ``carousel``, and ``story`` pack the minimum source set,
upload it to private R2 at ``render-jobs/<job_id>/input.<ext>`` and trigger the
matching GitHub Actions workflow. Nothing private enters Git or GitHub
Artifacts.

Packing hygiene: rendered segments, masters, ``__pycache__``, ``.hyperframes``,
``node_modules``, ``.git``, the reel/carousel ``out/`` folder, and carousel
``media`` aliases are always excluded. Symlinks to the brand kit, fonts, and
logos are dereferenced so every bundle is self-contained. Absolute ``media``
symlinks are normalised to relative ``assets``, and legacy ``SFX_DIR``
references are satisfied by bundling the SFX kit under ``_ci_sfx``.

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
    from . import ci_job, clone_voice, r2_storage
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ci_job  # type: ignore[no-redef]
    import clone_voice  # type: ignore[no-redef]
    import r2_storage  # type: ignore[no-redef]

DEFAULT_REPO = os.environ.get("CASTIARIO_RENDER_REPO", "Fsince94/castiario-render-engine")
DEFAULT_REF = "main"
DEFAULT_API = "https://api.github.com"
COURSE_WORKFLOW = "render-course.yml"
REEL_WORKFLOW = "render-reel.yml"
CAROUSEL_WORKFLOW = "render-carousel.yml"
STORY_WORKFLOW = "render-story.yml"
VOICE_WORKFLOW = "clone-voice.yml"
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

CAROUSEL_SKIP_DIRS = {
    "out", "media", "__pycache__", "node_modules", ".git", ".raea",
    ".hyperframes", ".pytest_cache", ".venv", ".idea",
}
CAROUSEL_SKIP_SUFFIXES = {".mp4", ".pyc", ".pyo", ".tar.zst", ".tar.gz", ".part"}
CAROUSEL_SKIP_NAMES = {"media", "staged-container.json", ".DS_Store", "Thumbs.db"}

STORY_SKIP_DIRS = {
    "out", "media", "__pycache__", ".git", ".raea", ".hyperframes",
    ".pytest_cache", ".venv", ".idea", "_ci_source", "_ci_assets", "_ci_sfx",
}
STORY_SKIP_SUFFIXES = {".mp4", ".mov", ".mkv", ".pyc", ".pyo", ".tar.zst",
                       ".tar.gz", ".part"}
STORY_SKIP_NAMES = {".DS_Store", "Thumbs.db"}

CI_SFX_ARCNAME = "reel/_ci_sfx/earshot-film-kit"
CI_STORY_SFX_ARCNAME = "story/_ci_sfx/earshot-film-kit"
CI_STORY_ASSETS_ARCNAME = "story/_ci_assets"
CI_STORY_SOURCE_ARCNAME = "story/_ci_source/video.mp4"
CAROUSEL_ARCNAME = "carousel"
STORY_ARCNAME = "story"
DEFAULT_CAROUSEL_FRAMES = 7
STORY_SCRIPT_NAME = "build_story.py"

_CAROUSEL_TOTAL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+TOTAL\s*=\s*(\d+)\s*;?",
    re.MULTILINE,
)
_STORY_ASSETS_RE = re.compile(
    r'^ASSETS_ROOT\s*=\s*Path\("(?P<value>[^"]+)"\)', re.MULTILINE
)
_STORY_SOURCE_RE = re.compile(
    r'^SOURCE_VIDEO\s*=\s*Path\("(?P<value>[^"]+)"\)', re.MULTILINE
)
STORY_VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".m4v")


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


def _walk_with_symlinks(base: Path, skip_dirs: set[str] | None = None):
    """Yield regular files under ``base``, following symlinks without cycles."""
    skip = REEL_SKIP_DIRS if skip_dirs is None else skip_dirs
    visited: set[str] = set()
    for root, dirnames, filenames in os.walk(base, followlinks=True):
        real_root = os.path.realpath(root)
        if real_root in visited:
            dirnames[:] = []
            continue
        visited.add(real_root)
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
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


def detect_carousel_frames(carousel_dir: Path) -> int | None:
    """Read ``TOTAL = <N>`` from the carousel ``edit.tsx``."""
    edit_path = Path(carousel_dir) / "edit.tsx"
    if not edit_path.is_file():
        return None
    match = _CAROUSEL_TOTAL_RE.search(edit_path.read_text(encoding="utf-8"))
    if not match:
        return None
    value = int(match.group(1))
    return value if value > 0 else None


def build_carousel_file_list(carousel_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(archive path, source path)`` pairs for a carousel project.

    File and directory symlinks (``components/castiario-kit.tsx``,
    ``components/tokens.ts``, ``assets/fonts``, ``assets/logos``,
    ``assets/brand-icons``) are walked through so the bundle is fully
    self-contained on GitHub Actions. The absolute ``media`` alias and the
    local ``out/`` folder are always excluded.
    """
    carousel_dir = Path(carousel_dir).expanduser().resolve()
    if not carousel_dir.is_dir():
        raise DispatchError("carousel directory not found")
    if not (carousel_dir / "edit.tsx").is_file():
        raise DispatchError("edit.tsx not found in the carousel directory")

    entries: list[tuple[str, Path]] = []
    for path in _walk_with_symlinks(carousel_dir, CAROUSEL_SKIP_DIRS):
        try:
            relative = path.relative_to(carousel_dir)
        except ValueError:
            continue
        if _skipped(relative, CAROUSEL_SKIP_DIRS, CAROUSEL_SKIP_SUFFIXES,
                    CAROUSEL_SKIP_NAMES):
            continue
        entries.append((f"{CAROUSEL_ARCNAME}/{relative.as_posix()}", path))

    if not entries:
        raise DispatchError("carousel directory has no packable files")
    return entries


def story_references(text: str) -> set[str]:
    """Return the shared asset folders a story script references."""
    refs: set[str] = set()
    if re.search(r"\bFONTS?_DIR\b|/fonts", text):
        refs.add("fonts")
    if re.search(r"\bBGM|bgm\.mp3|/bgm", text):
        refs.add("bgm")
    if re.search(r"\bICON|\blogos?\b|/logos?", text):
        refs.add("logos")
    return refs


def detect_story_assets_root(story_dir: Path, text: str = "",
                             explicit: Path | None = None) -> Path | None:
    """Locate the shared Castiario assets tree used by a story script."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get("CASTIARIO_ASSETS_ROOT")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(Path(story_dir) / "_ci_assets")
    match = _STORY_ASSETS_RE.search(text)
    if match:
        candidates.append(Path(match.group("value")).expanduser())
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate.resolve()
    return None


def detect_story_source_video(story_dir: Path, explicit: Path | None = None,
                              text: str = "") -> Path | None:
    """Locate the optional source clip a story script cuts from."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get("CASTIARIO_SOURCE_VIDEO")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(Path(story_dir) / "_ci_source" / "video.mp4")
    match = _STORY_SOURCE_RE.search(text)
    if match:
        candidates.append(Path(match.group("value")).expanduser())
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()
    return None


def build_story_file_list(story_dir: Path, source_video: Path | None = None,
                          assets_root: Path | None = None,
                          sfx_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Return ``(archive path, source path)`` pairs for a story project.

    Local ``build_story.py`` and ``assets/``/``components/`` travel as-is, an
    optional source clip is rebased to ``story/_ci_source/video.mp4``, and the
    shared Castiario fonts, logos, bgm, and SFX kit are bundled under
    ``story/_ci_assets`` and ``story/_ci_sfx`` when the script references them.
    """
    story_dir = Path(story_dir).expanduser().resolve()
    if not story_dir.is_dir():
        raise DispatchError("story directory not found")
    script_path = story_dir / STORY_SCRIPT_NAME
    if not script_path.is_file():
        raise DispatchError(f"{STORY_SCRIPT_NAME} not found in the story directory")
    text = script_path.read_text(encoding="utf-8")

    entries: list[tuple[str, Path]] = []
    for path in _walk_with_symlinks(story_dir, STORY_SKIP_DIRS):
        try:
            relative = path.relative_to(story_dir)
        except ValueError:
            continue
        if _skipped(relative, STORY_SKIP_DIRS, STORY_SKIP_SUFFIXES,
                    STORY_SKIP_NAMES):
            continue
        entries.append((f"{STORY_ARCNAME}/{relative.as_posix()}", path))

    video = detect_story_source_video(story_dir, source_video, text)
    if video is not None:
        entries.append((CI_STORY_SOURCE_ARCNAME, video))

    root = detect_story_assets_root(story_dir, text, assets_root)
    if root is not None:
        for folder in sorted(story_references(text)):
            shared = root / folder
            if not shared.is_dir():
                continue
            for path in sorted(shared.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(shared).as_posix()
                entries.append(
                    (f"{CI_STORY_ASSETS_ARCNAME}/{folder}/{relative}", path)
                )

    kit = detect_sfx_kit(story_dir, sfx_dir, text)
    if kit is not None:
        for path in sorted(kit.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(kit).as_posix()
            entries.append((f"{CI_STORY_SFX_ARCNAME}/{relative}", path))

    if not entries:
        raise DispatchError("story directory has no packable files")
    return entries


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


def _add_dereferenced(tar: tarfile.TarFile, source: Path, arcname: str) -> None:
    """Store file contents, never a symlink, so bundles stay self-contained."""
    tar.dereference = True
    tar.add(str(source), arcname=arcname, recursive=False)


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
                _add_dereferenced(tar, source, arcname)
        return out_path

    with tempfile.TemporaryDirectory(prefix="castiario-pack-") as tmp_dir:
        tar_path = Path(tmp_dir) / "bundle.tar"
        with tarfile.open(tar_path, "w") as tar:
            for arcname, source in entries:
                _add_dereferenced(tar, source, arcname)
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


def command_carousel(args: argparse.Namespace) -> int:
    carousel_dir = Path(args.carousel_dir).expanduser().resolve()
    if not (carousel_dir / "edit.tsx").is_file():
        raise DispatchError("edit.tsx not found in the carousel directory")
    detected = detect_carousel_frames(carousel_dir)
    frames = args.frames or detected or DEFAULT_CAROUSEL_FRAMES
    if frames < 1:
        raise DispatchError("frames must be a positive integer")
    media_action = normalize_media_symlink(
        carousel_dir, apply=not (args.dry_run or args.pack_only))
    entries = build_carousel_file_list(carousel_dir)
    job_id = args.job_id or make_job_id("carousel")
    bundle = Path(args.pack_only) if args.pack_only else (
        Path(tempfile.gettempdir()) / f"castiario-{job_id}.tar.zst")
    source = "edit.tsx TOTAL" if detected else "default"

    if args.dry_run:
        _print_plan("carousel", job_id, [f"slide-01..{frames:02d}"], entries,
                    bundle, CAROUSEL_WORKFLOW, args.repo, args.ref)
        print(f"frames      {frames} ({source})")
        print(f"media       {media_action}")
        print("dry-run     no upload, no dispatch")
        return 0

    packed = pack_bundle(entries, bundle)
    if args.pack_only:
        print(f"bundle      {packed}  {packed.stat().st_size / MIB:.2f} MiB")
        print(f"entries     {len(entries)}")
        print(f"frames      {frames} ({source})")
        print(f"media       {media_action}")
        return 0

    client = r2_storage.R2Client.from_env(args.env_file)
    key = f"render-jobs/{job_id}/input.{bundle_ext(packed)}"
    info = client.put_file(packed, key, content_type="application/octet-stream")
    token = load_github_token(args.github_env_file)
    dispatch_workflow(
        args.repo, CAROUSEL_WORKFLOW, args.ref,
        {
            "job_id": job_id,
            "archive_ext": bundle_ext(packed),
            "frames": str(frames),
            "send_telegram": "false" if args.no_telegram else "true",
        },
        token,
    )
    _print_plan("carousel", job_id, [f"slide-01..{frames:02d}"], entries,
                packed, CAROUSEL_WORKFLOW, args.repo, args.ref)
    print(f"frames      {frames} ({source})")
    print(f"media       {media_action}")
    print(f"uploaded    {info['size'] / MIB:.2f} MiB sha256={info['sha256'][:12]}")
    print(f"pull        python3 pipeline/dispatch.py pull {job_id} --dest renders/{job_id}")
    print(f"cleanup     python3 pipeline/dispatch.py cleanup {job_id}")
    return 0


def command_story(args: argparse.Namespace) -> int:
    story_dir = Path(args.story_dir).expanduser().resolve()
    if not (story_dir / STORY_SCRIPT_NAME).is_file():
        raise DispatchError(f"{STORY_SCRIPT_NAME} not found in the story directory")
    entries = build_story_file_list(
        story_dir, args.source_video, args.assets_root, args.sfx_dir)
    job_id = args.job_id or make_job_id("story")
    bundle = Path(args.pack_only) if args.pack_only else (
        Path(tempfile.gettempdir()) / f"castiario-{job_id}.tar.zst")
    source_bundled = any(arc == CI_STORY_SOURCE_ARCNAME for arc, _ in entries)
    assets_bundled = any(arc.startswith(CI_STORY_ASSETS_ARCNAME)
                         for arc, _ in entries)
    sfx_bundled = any(arc.startswith(CI_STORY_SFX_ARCNAME) for arc, _ in entries)

    if args.dry_run:
        _print_plan("story", job_id, ["story"], entries, bundle,
                    STORY_WORKFLOW, args.repo, args.ref)
        print(f"source      {'bundled' if source_bundled else 'not referenced'}")
        print(f"assets      {'bundled' if assets_bundled else 'not referenced'}")
        print(f"sfx kit     {'bundled' if sfx_bundled else 'not referenced'}")
        print("dry-run     no upload, no dispatch")
        return 0

    packed = pack_bundle(entries, bundle)
    if args.pack_only:
        print(f"bundle      {packed}  {packed.stat().st_size / MIB:.2f} MiB")
        print(f"entries     {len(entries)}")
        print(f"source      {'bundled' if source_bundled else 'not referenced'}")
        print(f"assets      {'bundled' if assets_bundled else 'not referenced'}")
        print(f"sfx kit     {'bundled' if sfx_bundled else 'not referenced'}")
        return 0

    client = r2_storage.R2Client.from_env(args.env_file)
    key = f"render-jobs/{job_id}/input.{bundle_ext(packed)}"
    info = client.put_file(packed, key, content_type="application/octet-stream")
    token = load_github_token(args.github_env_file)
    dispatch_workflow(
        args.repo, STORY_WORKFLOW, args.ref,
        {
            "job_id": job_id,
            "archive_ext": bundle_ext(packed),
            "send_telegram": "false" if args.no_telegram else "true",
        },
        token,
    )
    _print_plan("story", job_id, ["story"], entries, packed,
                STORY_WORKFLOW, args.repo, args.ref)
    print(f"source      {'bundled' if source_bundled else 'not referenced'}")
    print(f"assets      {'bundled' if assets_bundled else 'not referenced'}")
    print(f"sfx kit     {'bundled' if sfx_bundled else 'not referenced'}")
    print(f"uploaded    {info['size'] / MIB:.2f} MiB sha256={info['sha256'][:12]}")
    print(f"pull        python3 pipeline/dispatch.py pull {job_id} --dest renders/{job_id}")
    print(f"cleanup     python3 pipeline/dispatch.py cleanup {job_id}")
    return 0


def command_voice(args: argparse.Namespace) -> int:
    src = Path(args.dialogue_path).expanduser().resolve()
    dialogue_file = (src / "dialogue.json") if src.is_dir() else src
    if not dialogue_file.is_file():
        raise DispatchError("dialogue.json not found")
    ref_audio = Path(args.ref_audio).expanduser().resolve()
    ref_text = Path(args.ref_text).expanduser().resolve()
    if not ref_audio.is_file():
        raise DispatchError(f"reference audio not found: {ref_audio}")
    if not ref_text.is_file():
        raise DispatchError(f"reference transcript not found: {ref_text}")

    try:
        tts_engine, model_id = clone_voice.resolve_engine_and_model(
            getattr(args, "engine", clone_voice.DEFAULT_ENGINE),
            getattr(args, "model_id", ""),
        )
    except clone_voice.VoiceCloneError as exc:
        raise DispatchError(str(exc)) from None

    entries: list[tuple[str, Path]] = [
        ("voice/dialogue.json", dialogue_file),
        ("voice/ref.wav", ref_audio),
        ("voice/ref.txt", ref_text),
    ]
    job_id = args.job_id or make_job_id("voice")
    bundle = Path(args.pack_only) if args.pack_only else (
        Path(tempfile.gettempdir()) / f"castiario-{job_id}.tar.zst")

    if args.dry_run:
        _print_plan("voice", job_id, ["voiceover"], entries,
                    bundle, VOICE_WORKFLOW, args.repo, args.ref)
        print(f"engine      {tts_engine}")
        print(f"model       {model_id}")
        print(f"language    {args.language}")
        if tts_engine == clone_voice.ENGINE_FISH_S2:
            print("license     Fish Audio Research License (non-commercial)")
        print("dry-run     no upload, no dispatch")
        return 0

    packed = pack_bundle(entries, bundle)
    if args.pack_only:
        print(f"bundle      {packed}  {packed.stat().st_size / MIB:.2f} MiB")
        print(f"entries     {len(entries)}")
        return 0

    client = r2_storage.R2Client.from_env(args.env_file)
    key = f"render-jobs/{job_id}/input.{bundle_ext(packed)}"
    info = client.put_file(packed, key, content_type="application/octet-stream")
    token = load_github_token(args.github_env_file)
    dispatch_workflow(
        repo=args.repo,
        workflow=VOICE_WORKFLOW,
        ref=args.ref,
        inputs={
            "job_id": job_id,
            "archive_ext": bundle_ext(packed),
            "tts_engine": tts_engine,
            "model_id": model_id,
            "language": args.language,
            "max_shards": str(max(1, min(20, int(getattr(args, "max_shards", 16))))),
            "send_telegram": "false" if args.no_telegram else "true",
        },
        token=token,
    )
    try:
        packed.unlink()
    except OSError:
        pass
    _print_plan("voice", job_id, ["voiceover"], entries, packed,
                VOICE_WORKFLOW, args.repo, args.ref)
    print(f"engine      {tts_engine}")
    print(f"model       {model_id}")
    print(f"language    {args.language}")
    if tts_engine == clone_voice.ENGINE_FISH_S2:
        print("license     Fish Audio Research License (non-commercial)")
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
    prefix = f"{base}/"

    objects = client.list_objects(prefix)
    if not objects:
        # Backward compatibility for jobs whose only output is the master.
        master_key = f"{base}/master.mp4"
        if client.head(master_key) is None:
            raise DispatchError(f"no outputs found for job {args.job_id}")
        info = client.get_file(master_key, dest / "master.mp4")
        print(f"master      {dest / 'master.mp4'}  {info['size'] / MIB:.2f} MiB")
        return 0

    downloaded: list[str] = []
    for entry in objects:
        key = entry["key"]
        if not key.startswith(prefix):
            continue
        relative = key[len(prefix):]
        if not relative or relative.endswith("/"):
            continue
        target = dest / relative
        info = client.get_file(key, target)
        downloaded.append(relative)
        if relative == "master.mp4":
            print(f"master      {target}  {info['size'] / MIB:.2f} MiB")
        elif relative == "preview.mp4":
            print(f"preview     {target}  {info['size'] / MIB:.2f} MiB")

    print(f"outputs     {len(downloaded)} files")
    if args.include_report:
        state = "included" if "qa-report.json" in downloaded else "missing"
        print(f"report      {state}")
    if args.include_keyframes:
        count = sum(1 for name in downloaded if name.startswith("keyframes/"))
        print(f"keyframes   {count} files")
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

    carousel = sub.add_parser("carousel", help="dispatch a 4:5 carousel render")
    carousel.add_argument("carousel_dir", type=Path)
    carousel.add_argument("--frames", type=int, default=None,
                          help="number of slides (default: TOTAL from edit.tsx)")
    carousel.add_argument("--job-id", default="",
                          help="explicit job ID (default: generated)")
    carousel.add_argument("--pack-only", default="",
                          help="write the bundle and stop")
    carousel.add_argument("--dry-run", action="store_true",
                          help="plan only, no network")
    carousel.add_argument("--no-telegram", action="store_true")
    carousel.add_argument("--repo", default=argparse.SUPPRESS,
                          help="GitHub repository (overrides the global flag)")
    carousel.add_argument("--ref", default=argparse.SUPPRESS,
                          help="git ref (overrides the global flag)")
    _common(carousel)

    story = sub.add_parser("story", help="dispatch a 9:16 story render")
    story.add_argument("story_dir", type=Path)
    story.add_argument("--source-video", type=Path, default=None,
                       help="source clip bundled as _ci_source/video.mp4")
    story.add_argument("--assets-root", type=Path, default=None,
                       help="shared Castiario assets tree to bundle")
    story.add_argument("--sfx-dir", type=Path, default=None,
                       help="SFX kit to bundle as _ci_sfx/earshot-film-kit")
    story.add_argument("--job-id", default="",
                       help="explicit job ID (default: generated)")
    story.add_argument("--pack-only", default="",
                       help="write the bundle and stop")
    story.add_argument("--dry-run", action="store_true",
                       help="plan only, no network")
    story.add_argument("--no-telegram", action="store_true")
    story.add_argument("--repo", default=argparse.SUPPRESS,
                       help="GitHub repository (overrides the global flag)")
    story.add_argument("--ref", default=argparse.SUPPRESS,
                       help="git ref (overrides the global flag)")
    _common(story)

    voice = sub.add_parser(
        "voice",
        help="dispatch a zero-shot voice clone job (Qwen3-TTS 0.6B/1.7B, ZONOS3-Mini, Audio8-TTS, VoxCPM2 or Fish Audio S2 Pro)",
    )
    voice.add_argument("dialogue_path", type=Path, help="reel directory or dialogue.json path")
    voice.add_argument("--ref-audio", type=Path, required=True, help="clean 3-10s speaker ref WAV")
    voice.add_argument("--ref-text", type=Path, required=True, help="verbatim transcript of ref WAV")
    voice.add_argument(
        "--engine",
        choices=clone_voice.VALID_ENGINES,
        default=clone_voice.DEFAULT_ENGINE,
        help="TTS engine profile: qwen3-0.6b, qwen3-1.7b, fish-s2-pro, zonos3-mini, audio8-realistic-air, or voxcpm2",
    )
    voice.add_argument(
        "--model-id",
        default="",
        help="optional model ID override (auto-resolved from --engine when empty)",
    )
    voice.add_argument("--language", default="Spanish")
    voice.add_argument("--max-shards", type=int, default=16, help="max parallel matrix runners (1-20, default: 16)")
    voice.add_argument("--job-id", default="", help="explicit job ID (default: generated)")
    voice.add_argument("--pack-only", default="", help="write the bundle and stop")
    voice.add_argument("--dry-run", action="store_true", help="plan only, no network")
    voice.add_argument("--no-telegram", action="store_true")
    voice.add_argument("--repo", default=argparse.SUPPRESS,
                       help="GitHub repository (overrides the global flag)")
    voice.add_argument("--ref", default=argparse.SUPPRESS,
                       help="git ref (overrides the global flag)")
    _common(voice)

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
    if args.command == "carousel":
        return command_carousel(args)
    if args.command == "story":
        return command_story(args)
    if args.command == "voice":
        return command_voice(args)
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
