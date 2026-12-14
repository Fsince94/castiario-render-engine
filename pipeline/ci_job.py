#!/usr/bin/env python3
"""GitHub Actions glue for the render workflows.

Keeps the YAML crisp: archive handling, scene matrix planning, directory
uploads, and segment downloads all live here and are unit testable offline.

Subcommands
-----------
``unpack``              extract an ``input.tar.zst`` / ``input.tar.gz`` bundle
``plan-course``         emit the scene matrix and module slug for ``plan``
``upload-dir``          upload every file of a directory under one R2 prefix
``download-segments``   fetch scene segments, falling back to a reuse job

All output destined for the workflow is opaque (job IDs, scene IDs, numbers).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

try:  # pragma: no cover - exercised through both import styles
    from . import r2_storage
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import r2_storage  # type: ignore[no-redef]

ARCHIVE_SUFFIXES = (".tar.zst", ".tar.gz")
CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".json": "application/json",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
    ".zst": "application/zstd",
    ".gz": "application/gzip",
}


class CiJobError(RuntimeError):
    """Raised for invalid bundles, manifests, or downloads."""


# --------------------------------------------------------------------------- #
# archives
# --------------------------------------------------------------------------- #
def archive_suffix(path: Path) -> str:
    name = str(path)
    for suffix in ARCHIVE_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    raise CiJobError(f"unsupported archive extension: {Path(path).name}")


def _validate_member(member: tarfile.TarInfo) -> None:
    name = member.name
    if name.startswith("/") or name.startswith("\\"):
        raise CiJobError("archive member uses an absolute path")
    parts = Path(name).parts
    if ".." in parts:
        raise CiJobError("archive member escapes the destination")
    if member.issym() or member.islnk():
        raise CiJobError("archive contains links, which bundles never use")


def unpack_archive(archive: Path, dest: Path) -> list[str]:
    """Extract a ``.tar.zst`` or ``.tar.gz`` bundle and return its members."""
    archive = Path(archive)
    if not archive.is_file():
        raise CiJobError(f"archive not found: {archive.name}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    suffix = archive_suffix(archive)

    tar_path = archive
    temp_dir: str | None = None
    try:
        if suffix == ".tar.zst":
            zstd = shutil.which("zstd")
            if zstd is None:
                raise CiJobError("zstd is required to unpack .tar.zst bundles")
            temp_dir = tempfile.mkdtemp(prefix="castiario-unpack-")
            tar_path = Path(temp_dir) / "bundle.tar"
            with tar_path.open("wb") as handle:
                proc = subprocess.run(
                    [zstd, "-d", "-q", "-c", str(archive)],
                    stdout=handle, stderr=subprocess.PIPE,
                )
            if proc.returncode != 0:
                raise CiJobError("zstd failed to decompress the bundle")

        members: list[str] = []
        with tarfile.open(tar_path, "r:*") as tar:
            for member in tar.getmembers():
                _validate_member(member)
            try:
                tar.extractall(dest, filter="data")
            except TypeError:  # Python < 3.11.4 without extraction filters
                tar.extractall(dest)
            members = [member.name for member in tar.getmembers()]
        return members
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def parse_scene_list(value: str | None) -> list[str] | None:
    """Parse ``a,b,c``; empty or ``None`` means "all scenes"."""
    if value is None:
        return None
    cleaned = [part.strip() for part in str(value).split(",") if part.strip()]
    return cleaned or None


def resolve_module_root(root: Path) -> Path:
    """Accept a module dir, a workspace dir, or an unpacked bundle root."""
    root = Path(root).expanduser().resolve()
    candidates = [
        root,
        root / "module",
        root / "reel",
    ]
    for candidate in candidates:
        if (candidate / "_produccion" / "scene-frames.json").is_file():
            return candidate.resolve()
        if (candidate / "scene-frames.json").is_file():
            return candidate.resolve()
    raise CiJobError("scene-frames.json not found under the provided root")


def resolve_carousel_dir(root: Path) -> Path:
    """Accept an unpacked bundle root or a carousel directory."""
    root = Path(root).expanduser().resolve()
    for candidate in (root / "carousel", root):
        if (candidate / "edit.tsx").is_file():
            return candidate.resolve()
    raise CiJobError("edit.tsx not found under the provided root")


def resolve_story_dir(root: Path) -> Path:
    """Accept an unpacked bundle root or a story directory."""
    root = Path(root).expanduser().resolve()
    for candidate in (root / "story", root):
        if (candidate / "build_story.py").is_file():
            return candidate.resolve()
    raise CiJobError("build_story.py not found under the provided root")


def load_manifest(root: Path) -> dict:
    module_dir = resolve_module_root(root)
    for candidate in (module_dir / "_produccion" / "scene-frames.json",
                      module_dir / "scene-frames.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise CiJobError(f"scene-frames.json is not valid JSON: {exc}") from None
            scenes = data.get("scenes") or []
            if not scenes:
                raise CiJobError("scene-frames.json has no scenes")
            data["_module_dir"] = str(module_dir)
            data["_prod_dir"] = str(candidate.parent)
            return data
    raise CiJobError("scene-frames.json not found")


def plan_course(root: Path, scenes: str | None = None,
                reuse_job: str = "", job_id: str = "") -> dict:
    """Return the matrix, scene list, and reuse map for one course job."""
    manifest = load_manifest(root)
    module_dir = Path(manifest["_module_dir"])
    available = [str(scene["scene"]) for scene in manifest["scenes"]]
    requested = parse_scene_list(scenes)
    if requested is None:
        selected = available
    else:
        unknown = [scene for scene in requested if scene not in available]
        if unknown:
            raise CiJobError("unknown scene id(s): " + ", ".join(unknown))
        selected = requested

    by_id = {str(scene["scene"]): scene for scene in manifest["scenes"]}
    include = [
        {"scene": scene, "frames": int(by_id[scene]["frame_count"])}
        for scene in selected
    ]
    fallback = reuse_job or job_id
    reuse_map = {scene: fallback for scene in selected}

    return {
        "scenes": selected,
        "matrix": {"include": include},
        "module_slug": module_dir.name,
        "module_dir": str(module_dir),
        "prod_dir": manifest["_prod_dir"],
        "scene_count": len(selected),
        "reuse_job": fallback,
        "reuse_map": reuse_map,
        "total_frames": sum(item["frames"] for item in include),
    }


def write_outputs(values: dict, output_file: Path | None = None) -> None:
    """Append ``key=value`` pairs to ``$GITHUB_OUTPUT`` (or a given file)."""
    target = output_file or (Path(os.environ["GITHUB_OUTPUT"])
                             if os.environ.get("GITHUB_OUTPUT") else None)
    if target is None:
        return
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            if isinstance(value, (dict, list)):
                serialized = json.dumps(value, separators=(",", ":"))
            else:
                serialized = str(value)
            handle.write(f"{key}={serialized}\n")


# --------------------------------------------------------------------------- #
# transfers
# --------------------------------------------------------------------------- #
def segments_prefix(job_id: str) -> str:
    return f"render-jobs/{job_id}/segments/"


def segment_key(job_id: str, scene: str) -> str:
    return f"{segments_prefix(job_id)}{scene}.video.mp4"


def download_segments(job_id: str, scenes: list[str], dest: Path,
                      reuse_job: str = "", client: "r2_storage.R2Client | None" = None,
                      env_file: Path | None = None) -> list[Path]:
    """Download segments, falling back to ``reuse_job`` for missing scenes."""
    client = client or r2_storage.R2Client.from_env(env_file)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    missing: list[str] = []
    for scene in scenes:
        key = segment_key(job_id, scene)
        if reuse_job and reuse_job != job_id:
            if client.head(key) is None:
                fallback = segment_key(reuse_job, scene)
                if client.head(fallback) is not None:
                    key = fallback
        if client.head(key) is None:
            missing.append(scene)
            continue
        target = dest / f"{scene}.video.mp4"
        client.get_file(key, target)
        written.append(target)
    if missing:
        raise CiJobError("missing segments: " + ", ".join(missing))
    return written


def upload_directory(directory: Path, prefix: str,
                     client: "r2_storage.R2Client | None" = None,
                     env_file: Path | None = None) -> list[str]:
    """Upload every file under ``directory`` beneath ``prefix``."""
    directory = Path(directory)
    if not directory.is_dir():
        raise CiJobError(f"directory not found: {directory.name}")
    client = client or r2_storage.R2Client.from_env(env_file)
    uploaded: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        key = f"{prefix.rstrip('/')}/{relative}"
        content_type = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        client.put_file(path, key, content_type=content_type)
        uploaded.append(key)
    return uploaded


def download_directory(prefix: str, dest: Path,
                       client: "r2_storage.R2Client | None" = None,
                       env_file: Path | None = None) -> list[Path]:
    """Download every object under ``prefix`` into ``dest`` preserving relative paths."""
    client = client or r2_storage.R2Client.from_env(env_file)
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    base = prefix.rstrip("/") + "/"
    objects = client.list_objects(base)
    written: list[Path] = []
    for obj in objects:
        key = str(obj.get("key") or "")
        if not key.startswith(base):
            continue
        rel = key[len(base):]
        if not rel or rel.endswith("/") or ".." in Path(rel).parts:
            continue
        target = (dest / rel).resolve()
        if not str(target).startswith(str(dest) + os.sep):
            raise CiJobError(f"unsafe key path: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        client.get_file(key, target)
        written.append(target)
    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ci_job.py",
        description="Workflow helper for unpacking bundles and moving segments.",
    )
    parser.add_argument("--env-file", type=Path, default=None,
                        help="dotenv file with R2_* credentials")
    sub = parser.add_subparsers(dest="command", required=True)

    unpack = sub.add_parser("unpack", help="extract an input bundle")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--dest", type=Path, required=True)

    plan = sub.add_parser("plan-course", help="print the scene matrix as JSON")
    plan.add_argument("--root", type=Path, required=True)
    plan.add_argument("--scenes", default="")
    plan.add_argument("--reuse-job", default="")
    plan.add_argument("--job-id", default="")
    plan.add_argument("--output-file", type=Path, default=None,
                      help="optional file that receives key=value workflow outputs")

    upload = sub.add_parser("upload-dir", help="upload a directory to R2")
    upload.add_argument("--dir", type=Path, required=True)
    upload.add_argument("--prefix", required=True)

    download_dir = sub.add_parser("download-dir", help="download a prefix from R2 into a directory")
    download_dir.add_argument("--prefix", required=True)
    download_dir.add_argument("--dest", type=Path, required=True)

    download = sub.add_parser("download-segments", help="fetch scene segments")
    download.add_argument("--job-id", required=True)
    download.add_argument("--reuse-job", default="")
    download.add_argument("--scenes", default="")
    download.add_argument("--root", type=Path, default=None,
                          help="module root used to resolve an empty --scenes")
    download.add_argument("--dest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "unpack":
        members = unpack_archive(args.archive, args.dest)
        print(f"UNPACK {len(members)} entries")
        return 0

    if args.command == "plan-course":
        plan = plan_course(args.root, args.scenes, args.reuse_job, args.job_id)
        write_outputs(
            {
                "scenes": plan["scenes"],
                "matrix": plan["matrix"],
                "module_slug": plan["module_slug"],
                "module_dir": plan["module_dir"],
                "scene_count": plan["scene_count"],
                "reuse_job": plan["reuse_job"],
                "total_frames": plan["total_frames"],
            },
            args.output_file,
        )
        print(json.dumps(plan, ensure_ascii=False))
        return 0

    if args.command == "upload-dir":
        uploaded = upload_directory(args.dir, args.prefix, env_file=args.env_file)
        print(f"UPLOAD {len(uploaded)} files")
        return 0

    if args.command == "download-dir":
        written = download_directory(args.prefix, args.dest, env_file=args.env_file)
        print(f"DOWNLOAD {len(written)} files")
        return 0

    if args.command == "download-segments":
        scenes = parse_scene_list(args.scenes)
        if scenes is None:
            if args.root is None:
                raise CiJobError("--scenes is empty and --root was not provided")
            plan = plan_course(args.root, "", args.reuse_job, args.job_id)
            scenes = plan["scenes"]
        written = download_segments(
            args.job_id, scenes, args.dest, reuse_job=args.reuse_job,
            env_file=args.env_file,
        )
        print(f"SEGMENTS {len(written)}")
        return 0

    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CiJobError, r2_storage.R2Error) as error:
        print(f"ERROR {r2_storage.redact(error)}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
