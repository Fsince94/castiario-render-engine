#!/usr/bin/env python3
"""Offline test suite for the Castiario render engine.

Nothing here touches the network, R2, GitHub, or Telegram. Media tests build a
tiny synthetic clip with ffmpeg when it is available and skip otherwise.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "pipeline"
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(PIPELINE))

import assemble_master  # noqa: E402
import ci_job  # noqa: E402
import clone_voice  # noqa: E402
import dispatch  # noqa: E402
import qa_media  # noqa: E402
import r2_storage  # noqa: E402
import render_carousel  # noqa: E402
import render_reel  # noqa: E402
import render_scene  # noqa: E402
import render_story  # noqa: E402
import telegram_notify  # noqa: E402

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
ACCESS_KEY = "AKIAEXAMPLEACCESS"
SECRET_KEY = "exampleSecretKeyThatMustNeverLeak"
ENDPOINT = "https://account123.r2.cloudflarestorage.com"
BUCKET = "castiario-render-private"
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def quote(value: str) -> str:
    return urllib.parse.quote(value, safe="-_.~")


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="render-engine-test-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()


# --------------------------------------------------------------------------- #
# r2_storage
# --------------------------------------------------------------------------- #
class SigV4Tests(unittest.TestCase):
    def test_signing_key_matches_manual_hmac_chain(self) -> None:
        date_stamp = "20260102"
        expected = hmac.new(
            hmac.new(
                hmac.new(
                    hmac.new(("AWS4" + SECRET_KEY).encode(), date_stamp.encode(),
                             hashlib.sha256).digest(),
                    b"auto", hashlib.sha256).digest(),
                b"s3", hashlib.sha256).digest(),
            b"aws4_request", hashlib.sha256).digest()
        self.assertEqual(
            r2_storage.sigv4_signing_key(SECRET_KEY, date_stamp), expected
        )

    def test_canonical_uri_encodes_key_and_handles_bucket_level(self) -> None:
        self.assertEqual(
            r2_storage.canonical_uri("bucket", "render-jobs/a b/c.mp4"),
            "/bucket/render-jobs/a%20b/c.mp4",
        )
        self.assertEqual(r2_storage.canonical_uri("bucket", ""), "/bucket")

    def test_canonical_query_sorts_and_encodes_once(self) -> None:
        query = r2_storage.canonical_query(
            [("prefix", "a/b c"), ("list-type", "2"), ("prefix", "a") ]
        )
        self.assertEqual(query, "list-type=2&prefix=a&prefix=a%2Fb%20c")

    def test_sign_request_is_deterministic_and_well_formed(self) -> None:
        signer = r2_storage.SigV4Signer(ACCESS_KEY, SECRET_KEY)
        headers, query = signer.sign_request(
            "PUT", "host.example", "/bucket/key.mp4",
            {"content-length": "3", "content-type": "video/mp4"},
            r2_storage.EMPTY_PAYLOAD_SHA256, now=FIXED_NOW,
        )
        self.assertEqual(query, "")
        self.assertEqual(headers["x-amz-date"], "20260102T030405Z")
        self.assertEqual(headers["host"], "host.example")
        signed = headers["authorization"].split("SignedHeaders=")[1].split(",")[0]
        self.assertEqual(signed, ";".join(sorted(signed.split(";"))))
        scope = headers["authorization"].split("Credential=")[1].split(",")[0]
        self.assertEqual(scope, f"{ACCESS_KEY}/20260102/auto/s3/aws4_request")
        self.assertIn("Signature=", headers["authorization"])
        self.assertEqual(len(headers["authorization"].rsplit("Signature=", 1)[1]), 64)

        canonical = r2_storage.build_canonical_request(
            "PUT", "/bucket/key.mp4", "", {
                "host": "host.example",
                "content-length": "3",
                "content-type": "video/mp4",
                "x-amz-content-sha256": r2_storage.EMPTY_PAYLOAD_SHA256,
                "x-amz-date": "20260102T030405Z",
            }, r2_storage.EMPTY_PAYLOAD_SHA256,
        )
        string_to_sign = signer.string_to_sign(
            "20260102T030405Z", f"20260102/auto/s3/aws4_request", canonical
        )
        expected = hmac.new(
            r2_storage.sigv4_signing_key(SECRET_KEY, "20260102"),
            string_to_sign.encode(), hashlib.sha256,
        ).hexdigest()
        self.assertEqual(headers["authorization"].rsplit("Signature=", 1)[1], expected)

    def test_presign_get_matches_independent_computation(self) -> None:
        url = r2_storage.presign_get_url(
            ENDPOINT, BUCKET, "render-jobs/job-1/output/master.mp4",
            ACCESS_KEY, SECRET_KEY, expires=3600, now=FIXED_NOW,
        )
        uri = "/castiario-render-private/render-jobs/job-1/output/master.mp4"
        host = "account123.r2.cloudflarestorage.com"
        scope = "20260102/auto/s3/aws4_request"
        params = {
            "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
            "X-Amz-Credential": f"{ACCESS_KEY}/{scope}",
            "X-Amz-Date": "20260102T030405Z",
            "X-Amz-Expires": "3600",
            "X-Amz-SignedHeaders": "host",
        }
        query = "&".join(
            f"{quote(name)}={quote(value)}" for name, value in sorted(params.items())
        )
        canonical = "\n".join(
            ["GET", uri, query, f"host:{host}\n", "host", "UNSIGNED-PAYLOAD"]
        )
        string_to_sign = "\n".join([
            "AWS4-HMAC-SHA256", "20260102T030405Z", scope,
            hashlib.sha256(canonical.encode()).hexdigest(),
        ])
        signature = hmac.new(
            r2_storage.sigv4_signing_key(SECRET_KEY, "20260102"),
            string_to_sign.encode(), hashlib.sha256,
        ).hexdigest()
        expected = f"{ENDPOINT}{uri}?{query}&X-Amz-Signature={signature}"
        self.assertEqual(url, expected)
        self.assertIn("X-Amz-Signature=", url)

    def test_presign_rejects_invalid_expiry(self) -> None:
        signer = r2_storage.SigV4Signer(ACCESS_KEY, SECRET_KEY)
        with self.assertRaises(r2_storage.R2Error):
            signer.presign_get("https", "host", "/bucket/key", expires=0)
        with self.assertRaises(r2_storage.R2Error):
            signer.presign_get("https", "host", "/bucket/key", expires=10 ** 9)

    def test_redaction_removes_secrets_and_query_strings(self) -> None:
        r2_storage.register_secret(SECRET_KEY)
        message = (
            f"failed for {SECRET_KEY} at "
            "https://host/bucket/key?X-Amz-Signature=deadbeef&X-Amz-Credential=abc"
        )
        cleaned = r2_storage.redact(message)
        self.assertNotIn(SECRET_KEY, cleaned)
        self.assertNotIn("deadbeef", cleaned)
        self.assertNotIn("X-Amz-Signature", cleaned)
        self.assertIn("?<redacted>", cleaned)

    def test_env_resolution_prefers_environment(self) -> None:
        env_file = Path(tempfile.mkdtemp()) / "prod.env"
        env_file.write_text(
            "R2_ENDPOINT=from-file\nR2_BUCKET=file-bucket\n"
            "R2_ACCESS_KEY_ID=file-key\nR2_SECRET_ACCESS_KEY=file-secret\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"R2_BUCKET": "env-bucket"}, clear=False):
            values = r2_storage.resolve_env(r2_storage.REQUIRED_KEYS, env_file)
        self.assertEqual(values["R2_BUCKET"], "env-bucket")
        self.assertEqual(values["R2_ENDPOINT"], "from-file")
        shutil.rmtree(env_file.parent, ignore_errors=True)

    def test_config_reports_missing_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(r2_storage.R2Error):
                    r2_storage.R2Config.from_env(Path(tmp) / "missing.env")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def make_course_module(root: Path, scenes: list[str] | None = None) -> Path:
    scenes = scenes or ["scene-01-intro", "scene-02-body"]
    module = root / "05-test-module"
    prod = module / "_produccion"
    hf = prod / "proyecto-hyperframes"
    (hf / "assets" / "audio").mkdir(parents=True)
    (hf / "assets" / "bgm").mkdir(parents=True)
    (hf / "compositions").mkdir(parents=True)
    (hf / "index.html").write_text("<html>index</html>\n", encoding="utf-8")
    (hf / "assets" / "audio" / "voiceover.mp3").write_bytes(b"vo")
    (hf / "assets" / "bgm" / "bgm.mp3").write_bytes(b"bgm")
    (hf / "assets" / "audio" / "sfx-bed.mp3").write_bytes(b"bed")
    (hf / ".hyperframes" / "cache").mkdir(parents=True)
    (hf / ".hyperframes" / "cache" / "chromium.bin").write_bytes(b"cache")
    for scene in scenes:
        (hf / "compositions" / f"{scene}.html").write_text("<html></html>", encoding="utf-8")
    (prod / "renders").mkdir(parents=True)
    (prod / "renders" / f"{scenes[0]}.video.mp4").write_bytes(b"not-a-real-mp4")
    (prod / "__pycache__").mkdir()
    (prod / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (prod / "guion-maestro.md").write_text("script", encoding="utf-8")
    (module / "master.mp4").write_bytes(b"master")
    manifest = {
        "fps": 30,
        "module_title": "Test Module",
        "total_duration_s": 60.0,
        "scenes": [
            {
                "index": index + 1,
                "scene": scene,
                "start_s": index * 30.0,
                "end_s": (index + 1) * 30.0,
                "duration_s": 30.0,
                "start_frame": index * 900,
                "end_frame": (index + 1) * 900,
                "frame_count": 900,
            }
            for index, scene in enumerate(scenes)
        ],
    }
    (prod / "scene-frames.json").write_text(json.dumps(manifest), encoding="utf-8")
    return module


def make_reel_project(root: Path, with_sfx: bool = True) -> tuple[Path, Path]:
    external = root / "external-assets"
    (external / "fonts").mkdir(parents=True)
    (external / "fonts" / "montserrat-400.ttf").write_bytes(b"font")

    reel = root / "reel-project"
    (reel / "assets" / "audio").mkdir(parents=True)
    (reel / "assets" / "bgm").mkdir(parents=True)
    (reel / "assets" / "audio" / "voiceover.mp3").write_bytes(b"vo")
    (reel / "assets" / "bgm" / "bgm.mp3").write_bytes(b"bgm")
    (reel / "assets" / "fonts").symlink_to(external / "fonts", target_is_directory=True)
    (reel / "media").symlink_to(reel / "assets", target_is_directory=True)
    (reel / "out").mkdir()
    (reel / "out" / "final.mp4").write_bytes(b"mp4")
    (reel / "staged-container.json").write_text("{}", encoding="utf-8")
    (reel / "__pycache__").mkdir()
    (reel / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (reel / "edit.tsx").write_text("export default 1;\n", encoding="utf-8")
    (reel / "timeline.json").write_text('{"total_duration_s": 60.0}', encoding="utf-8")
    (reel / "mix_audio.py").write_text(
        'from pathlib import Path\n'
        'SFX_DIR = Path("' + str(root / "missing-kit") + '")\n',
        encoding="utf-8",
    )

    kit = root / "sfx-kit"
    (kit / "nested").mkdir(parents=True)
    (kit / "impact.wav").write_bytes(b"wav")
    (kit / "nested" / "slide.wav").write_bytes(b"wav")
    return reel, kit


def make_carousel_project(root: Path, frames: int = 7) -> Path:
    brand = root / "brand-kit"
    (brand / "fonts").mkdir(parents=True)
    (brand / "fonts" / "montserrat-400.ttf").write_bytes(b"font")
    (brand / "logos").mkdir()
    (brand / "logos" / "icon-512.png").write_bytes(b"png")
    (brand / "castiario-kit.tsx").write_text("export const kit = 1;\n", encoding="utf-8")
    (brand / "tokens.ts").write_text("export const tokens = {};\n", encoding="utf-8")

    carousel = root / "carousel-project"
    (carousel / "components").mkdir(parents=True)
    (carousel / "assets" / "brand-icons").mkdir(parents=True)
    (carousel / "assets" / "brand-icons" / "openai.png").write_bytes(b"png")
    (carousel / "components" / "castiario-kit.tsx").symlink_to(
        brand / "castiario-kit.tsx")
    (carousel / "components" / "tokens.ts").symlink_to(brand / "tokens.ts")
    (carousel / "assets" / "fonts").symlink_to(
        brand / "fonts", target_is_directory=True)
    (carousel / "assets" / "logos").symlink_to(
        brand / "logos", target_is_directory=True)
    (carousel / "media").symlink_to(carousel / "assets", target_is_directory=True)
    (carousel / "out").mkdir()
    (carousel / "out" / "slide-01.jpg").write_bytes(b"jpg")
    (carousel / "out" / "stale.mp4").write_bytes(b"mp4")
    (carousel / "edit.tsx").write_text(
        f"const TOTAL = {frames};\n", encoding="utf-8")
    (carousel / "caption.txt").write_text("caption", encoding="utf-8")
    return carousel


def make_story_project(root: Path) -> tuple[Path, Path, Path, Path]:
    assets = root / "shared" / "assets"
    (assets / "fonts").mkdir(parents=True)
    (assets / "fonts" / "montserrat-600.ttf").write_bytes(b"font")
    (assets / "logos").mkdir()
    (assets / "logos" / "icon-512.png").write_bytes(b"png")
    (assets / "bgm").mkdir()
    (assets / "bgm" / "bgm.mp3").write_bytes(b"bgm")

    kit = root / "Audio" / "castiario-sfx" / "earshot-film-kit"
    kit.mkdir(parents=True)
    (kit / "impact.wav").write_bytes(b"wav")

    video = root / "source-video.mp4"
    video.write_bytes(b"mp4")

    story = root / "story-project"
    (story / "components").mkdir(parents=True)
    (story / "components" / "panel.tsx").write_text("export 1;\n", encoding="utf-8")
    (story / "out").mkdir()
    (story / "out" / "old.mp4").write_bytes(b"old")
    (story / "out" / "preview-grid.jpg").write_bytes(b"old")
    (story / "build_story.py").write_text(
        "from pathlib import Path\n"
        f'SOURCE_VIDEO = Path("{video}")\n'
        f'ASSETS_ROOT = Path("{assets}")\n'
        'FONTS_DIR = ASSETS_ROOT / "fonts"\n'
        'BGM_MP3 = ASSETS_ROOT / "bgm" / "bgm.mp3"\n'
        'ICON_PNG = ASSETS_ROOT / "logos" / "icon-512.png"\n'
        f'SFX_DIR = Path("{kit}")\n'
        "\n"
        "def main():\n"
        "    OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "    out_mp4 = OUT_DIR / \"story.mp4\"\n"
        "    grid_jpg = OUT_DIR / \"preview-grid.jpg\"\n"
        "    return out_mp4, grid_jpg\n",
        encoding="utf-8",
    )
    return story, assets, kit, video


def write_fake_raea(bin_dir: Path, png: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "raea"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, shutil, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "src = Path(os.environ['FAKE_RAEA_PNG'])\n"
        "if '--at' in args and os.environ.get('FAKE_RAEA_SINGLE') != '1':\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    for value in args[args.index('--at') + 1].split(','):\n"
        "        shutil.copyfile(src, out / f'frame-{int(value):05d}.png')\n"
        "elif '--at' in args:\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    shutil.copyfile(src, out / 'single.png')\n"
        "else:\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    shutil.copyfile(src, out)\n"
        "print('APPLIED')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def make_solid_png(path: Path, width: int, height: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"color=c=0x070a10:s={width}x{height}",
         "-frames:v", "1", str(path)],
        check=True,
    )
    return path


# --------------------------------------------------------------------------- #
# dispatch packing
# --------------------------------------------------------------------------- #
class PackingTests(TempDirTestCase):
    def test_course_list_excludes_render_artefacts_and_caches(self) -> None:
        module = make_course_module(self.tmp)
        entries = dispatch.build_course_file_list(module)
        arcs = [arc for arc, _ in entries]
        self.assertIn("module/_produccion/scene-frames.json", arcs)
        self.assertIn("module/_produccion/proyecto-hyperframes/index.html", arcs)
        self.assertIn("module/_produccion/guion-maestro.md", arcs)
        self.assertFalse(any("/renders/" in arc for arc in arcs))
        self.assertFalse(any("__pycache__" in arc for arc in arcs))
        self.assertFalse(any(".hyperframes" in arc for arc in arcs))
        self.assertFalse(any(arc.endswith(".mp4") for arc in arcs))
        self.assertFalse(any(arc.endswith(".pyc") for arc in arcs))

    def test_course_pack_round_trip_gzip(self) -> None:
        module = make_course_module(self.tmp)
        entries = dispatch.build_course_file_list(module)
        bundle = self.tmp / "bundle.tar.gz"
        packed = dispatch.pack_bundle(entries, bundle)
        self.assertEqual(packed.suffix, ".gz")
        dest = self.tmp / "unpacked"
        members = ci_job.unpack_archive(packed, dest)
        self.assertTrue(members)
        self.assertTrue((dest / "module" / "_produccion" / "scene-frames.json").is_file())
        self.assertTrue((dest / "module" / "_produccion" / "proyecto-hyperframes"
                         / "index.html").is_file())
        self.assertFalse((dest / "module" / "_produccion" / "renders").exists())
        self.assertEqual(
            (dest / "module" / "_produccion" / "guion-maestro.md").read_text(encoding="utf-8"),
            "script",
        )

    @unittest.skipUnless(shutil.which("zstd"), "zstd is not installed")
    def test_course_pack_round_trip_zstd(self) -> None:
        module = make_course_module(self.tmp)
        entries = dispatch.build_course_file_list(module)
        packed = dispatch.pack_bundle(entries, self.tmp / "bundle.tar.zst")
        self.assertTrue(str(packed).endswith(".tar.zst"))
        dest = self.tmp / "unpacked-zst"
        ci_job.unpack_archive(packed, dest)
        self.assertTrue((dest / "module" / "_produccion" / "scene-frames.json").is_file())

    def test_zstd_falls_back_to_gzip_when_unavailable(self) -> None:
        module = make_course_module(self.tmp)
        entries = dispatch.build_course_file_list(module)
        with mock.patch("dispatch.shutil.which", return_value=None):
            packed = dispatch.pack_bundle(entries, self.tmp / "bundle.tar.zst")
        self.assertTrue(str(packed).endswith(".tar.gz"))
        dest = self.tmp / "fallback"
        ci_job.unpack_archive(packed, dest)
        self.assertFalse((dest / "module" / "master.mp4").exists())

    def test_reel_normalizes_absolute_media_symlink(self) -> None:
        reel, _ = make_reel_project(self.tmp)
        self.assertEqual(dispatch.media_symlink_status(reel), "would-normalize:media->assets")
        action = dispatch.normalize_media_symlink(reel)
        self.assertEqual(action, "normalized:media->assets")
        self.assertEqual(os.readlink(reel / "media"), "assets")
        self.assertEqual(dispatch.normalize_media_symlink(reel), "already-relative")

    def test_reel_list_dereferences_symlinks_and_excludes_out(self) -> None:
        reel, kit = make_reel_project(self.tmp)
        dispatch.normalize_media_symlink(reel)
        entries = dispatch.build_reel_file_list(reel, sfx_dir=kit)
        arcs = [arc for arc, _ in entries]
        self.assertIn("reel/edit.tsx", arcs)
        self.assertIn("reel/assets/audio/voiceover.mp3", arcs)
        self.assertIn("reel/assets/fonts/montserrat-400.ttf", arcs)
        self.assertIn("reel/_ci_sfx/earshot-film-kit/impact.wav", arcs)
        self.assertIn("reel/_ci_sfx/earshot-film-kit/nested/slide.wav", arcs)
        self.assertFalse(any(arc.startswith("reel/out/") for arc in arcs))
        self.assertFalse(any(arc.endswith(".mp4") for arc in arcs))
        self.assertFalse(any("staged-container.json" in arc for arc in arcs))
        self.assertFalse(any(arc == "reel/media" for arc in arcs))
        self.assertFalse(any("__pycache__" in arc for arc in arcs))

    def test_reel_pack_round_trip(self) -> None:
        reel, kit = make_reel_project(self.tmp)
        dispatch.normalize_media_symlink(reel)
        entries = dispatch.build_reel_file_list(reel, sfx_dir=kit)
        packed = dispatch.pack_bundle(entries, self.tmp / "reel.tar.gz")
        dest = self.tmp / "reel-out"
        ci_job.unpack_archive(packed, dest)
        self.assertEqual((dest / "reel" / "edit.tsx").read_text(encoding="utf-8"),
                         "export default 1;\n")
        self.assertTrue((dest / "reel" / "assets" / "fonts" / "montserrat-400.ttf").is_file())
        self.assertTrue((dest / "reel" / "_ci_sfx" / "earshot-film-kit"
                         / "impact.wav").is_file())
        self.assertFalse((dest / "reel" / "out").exists())
        self.assertFalse((dest / "reel" / "media").exists())

    def test_entries_size_sums_sources(self) -> None:
        module = make_course_module(self.tmp)
        entries = dispatch.build_course_file_list(module)
        total = dispatch.entries_size(entries)
        self.assertGreater(total, 0)
        self.assertEqual(total, sum(path.stat().st_size for _, path in entries))

    def test_job_ids_are_opaque_and_unique(self) -> None:
        first = dispatch.make_job_id("course")
        second = dispatch.make_job_id("course")
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("course-"))
        for token in ("05-apps", "redes", "castiario"):
            self.assertNotIn(token, first.lower())


# --------------------------------------------------------------------------- #
# ci_job planning
# --------------------------------------------------------------------------- #
class PlanCourseTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.module = make_course_module(self.tmp, ["s1", "s2", "s3"])

    def test_all_scenes_when_selection_is_empty(self) -> None:
        plan = ci_job.plan_course(self.module)
        self.assertEqual(plan["scenes"], ["s1", "s2", "s3"])
        self.assertEqual(plan["scene_count"], 3)
        self.assertEqual(plan["matrix"]["include"][0], {"scene": "s1", "frames": 900})
        self.assertEqual(plan["module_slug"], "05-test-module")
        self.assertEqual(plan["total_frames"], 2700)

    def test_subset_selection(self) -> None:
        plan = ci_job.plan_course(self.module, "s3,s1")
        self.assertEqual(plan["scenes"], ["s3", "s1"])
        self.assertEqual([item["scene"] for item in plan["matrix"]["include"]], ["s3", "s1"])

    def test_invalid_scene_raises(self) -> None:
        with self.assertRaises(ci_job.CiJobError):
            ci_job.plan_course(self.module, "s1,nope")

    def test_reuse_job_resolution_map(self) -> None:
        plan = ci_job.plan_course(self.module, "", reuse_job="course-old", job_id="course-new")
        self.assertEqual(plan["reuse_map"], {"s1": "course-old", "s2": "course-old",
                                             "s3": "course-old"})
        plan = ci_job.plan_course(self.module, "", job_id="course-new")
        self.assertEqual(plan["reuse_job"], "course-new")

    def test_parse_scene_list(self) -> None:
        self.assertIsNone(ci_job.parse_scene_list(""))
        self.assertIsNone(ci_job.parse_scene_list(None))
        self.assertEqual(ci_job.parse_scene_list(" a , b ,, "), ["a", "b"])

    def test_write_outputs_serializes_json_values(self) -> None:
        target = self.tmp / "github-output.txt"
        ci_job.write_outputs(
            {"scenes": ["a", "b"], "matrix": {"include": [{"scene": "a"}]}, "count": 1},
            target,
        )
        lines = target.read_text(encoding="utf-8").splitlines()
        self.assertIn('scenes=["a","b"]', lines)
        self.assertIn('matrix={"include":[{"scene":"a"}]}', lines)
        self.assertIn("count=1", lines)

    def test_resolve_module_root_accepts_bundle_root(self) -> None:
        bundle_root = self.tmp / "render-work"
        bundle_root.mkdir()
        (bundle_root / "module").symlink_to(self.module, target_is_directory=True)
        self.assertEqual(ci_job.resolve_module_root(bundle_root), self.module)


# --------------------------------------------------------------------------- #
# qa_media
# --------------------------------------------------------------------------- #
GOOD_COURSE = {
    "width": 1920, "height": 1080, "fps": 30.0, "codec_name": "h264",
    "pix_fmt": "yuv420p", "nb_frames": 900, "duration_s": 30.0,
    "video_streams": 1, "audio_streams": 1, "audio_codec": "aac",
    "sample_rate": 48000, "channels": 2, "size_bytes": 1234,
}


class QaMediaTests(unittest.TestCase):
    def test_course_profile_passes(self) -> None:
        report = qa_media.evaluate(GOOD_COURSE, [], -1.2, "course")
        self.assertEqual(report["verdict"], "PASS", report["checks"])
        self.assertEqual(report["failed_checks"], [])

    def test_reel_resolution_is_required_for_reel_profile(self) -> None:
        report = qa_media.evaluate(GOOD_COURSE, [], -1.2, "reel")
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("resolution", report["failed_checks"])

        reel_metrics = dict(GOOD_COURSE, width=1080, height=1920)
        report = qa_media.evaluate(reel_metrics, [], -1.2, "reel")
        self.assertEqual(report["verdict"], "PASS", report["checks"])

    def test_frame_rate_tolerance(self) -> None:
        self.assertEqual(
            qa_media.evaluate(dict(GOOD_COURSE, fps=30.09), [], -1.2, "course")["verdict"],
            "PASS",
        )
        self.assertEqual(
            qa_media.evaluate(dict(GOOD_COURSE, fps=29.5), [], -1.2, "course")["verdict"],
            "FAIL",
        )

    def test_peak_window(self) -> None:
        self.assertEqual(qa_media.evaluate(GOOD_COURSE, [], -0.05, "course")["verdict"], "FAIL")
        self.assertEqual(qa_media.evaluate(GOOD_COURSE, [], -40.0, "course")["verdict"], "FAIL")
        self.assertEqual(qa_media.evaluate(GOOD_COURSE, [], -0.1, "course")["verdict"], "PASS")
        self.assertEqual(qa_media.evaluate(GOOD_COURSE, [], None, "course")["verdict"], "FAIL")

    def test_decode_audio_and_codec_failures(self) -> None:
        self.assertIn("decode", qa_media.evaluate(GOOD_COURSE, ["boom"], -1.2,
                                                 "course")["failed_checks"])
        self.assertIn("audio_stream", qa_media.evaluate(
            dict(GOOD_COURSE, audio_streams=0), [], -1.2, "course")["failed_checks"])
        self.assertIn("audio_format", qa_media.evaluate(
            dict(GOOD_COURSE, sample_rate=44100), [], -1.2, "course")["failed_checks"])
        self.assertIn("pixel_format", qa_media.evaluate(
            dict(GOOD_COURSE, pix_fmt="yuv444p"), [], -1.2, "course")["failed_checks"])
        self.assertIn("video_codec", qa_media.evaluate(
            dict(GOOD_COURSE, codec_name="hevc"), [], -1.2, "course")["failed_checks"])

    def test_unknown_profile_raises(self) -> None:
        with self.assertRaises(qa_media.QaError):
            qa_media.evaluate(GOOD_COURSE, [], -1.2, "unknown")

    def test_probe_media_parses_mocked_ffprobe(self) -> None:
        payload = {
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080,
                 "avg_frame_rate": "30/1", "r_frame_rate": "30/1",
                 "codec_name": "h264", "pix_fmt": "yuv420p", "nb_frames": "900",
                 "duration": "30.000000"},
                {"codec_type": "audio", "codec_name": "aac",
                 "sample_rate": "48000", "channels": 2},
            ],
            "format": {"duration": "30.000000", "size": "12345"},
        }

        class FakeProc:
            returncode = 0
            stdout = json.dumps(payload)
            stderr = ""

        with mock.patch("qa_media.subprocess.run", return_value=FakeProc()):
            metrics = qa_media.probe_media(Path("master.mp4"))
        self.assertEqual(metrics["width"], 1920)
        self.assertEqual(metrics["height"], 1080)
        self.assertEqual(metrics["fps"], 30.0)
        self.assertEqual(metrics["nb_frames"], 900)
        self.assertEqual(metrics["sample_rate"], 48000)
        self.assertEqual(metrics["channels"], 2)
        self.assertEqual(metrics["size_bytes"], 12345)

    def test_decode_and_level_parsing_use_ffmpeg_output(self) -> None:
        class DecodeProc:
            returncode = 0
            stdout = ""
            stderr = ""

        with mock.patch("qa_media.subprocess.run", return_value=DecodeProc()):
            self.assertEqual(qa_media.decode_check(Path("master.mp4")), [])

        class LoudProc:
            returncode = 0
            stdout = ""
            stderr = "[Parsed_volumedetect_0] max_volume: -1.4 dB\nmean_volume: -18.2 dB"

        with mock.patch("qa_media.subprocess.run", return_value=LoudProc()):
            self.assertEqual(qa_media.measure_levels(Path("master.mp4")), (-1.4, -18.2))

    def test_decode_check_reports_ffmpeg_errors(self) -> None:
        class BadProc:
            returncode = 1
            stdout = ""
            stderr = "master.mp4: Invalid data found when processing input"

        with mock.patch("qa_media.subprocess.run", return_value=BadProc()):
            errors = qa_media.decode_check(Path("master.mp4"))
        self.assertEqual(len(errors), 2)
        self.assertIn("Invalid data", errors[0])
        self.assertIn("ffmpeg exit 1", errors[1])

    def test_report_file_contains_only_technical_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            report = qa_media.evaluate(GOOD_COURSE, [], -1.2, "course")
            report["file"] = "master.mp4"
            report["technical"] = dict(GOOD_COURSE, peak_db=-1.2, mean_db=-18.0,
                                       decode_errors=0)
            qa_media.write_report(report, target)
            text = target.read_text(encoding="utf-8")
            payload = json.loads(text)
            self.assertEqual(payload["verdict"], "PASS")
            for forbidden in ("caption", "guion", "scene-0", "R2_", "token"):
                self.assertNotIn(forbidden, text)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "ffmpeg is not installed")
    def test_synthetic_clip_passes_course_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "master.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=0.7",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.7",
                    "-filter:a", "volume=0.4",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-shortest", str(video),
                ],
                check=True,
                capture_output=True,
            )
            report = qa_media.build_report(video, "course")
            self.assertEqual(report["verdict"], "PASS", report["checks"])
            self.assertEqual(report["technical"]["width"], 1920)
            self.assertEqual(report["technical"]["sample_rate"], 48000)

            report_path = Path(tmp) / "qa-report.json"
            with redirect_stdout(io.StringIO()):
                code = qa_media.main([
                    "--profile", "course", "--video", str(video),
                    "--report", str(report_path), "--ci-quiet",
                ])
            self.assertEqual(code, 0)
            self.assertTrue(report_path.is_file())


# --------------------------------------------------------------------------- #
# telegram_notify
# --------------------------------------------------------------------------- #
class TelegramTests(TempDirTestCase):
    def env_file(self) -> Path:
        return self.tmp / "missing.env"

    def run_main(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = telegram_notify.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_route_threshold(self) -> None:
        self.assertEqual(telegram_notify.plan_route(48 * 1024 * 1024), "direct_video")
        self.assertEqual(telegram_notify.plan_route(48 * 1024 * 1024 + 1),
                         "r2_presigned_link")

    def test_dry_run_small_uses_direct_video(self) -> None:
        video = self.tmp / "small.mp4"
        video.write_bytes(b"0" * (1024 * 1024))
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "",
                                          "TELEGRAM_ADMIN_ID": ""}, clear=False):
            code, out, _ = self.run_main([
                "--video", str(video), "--dry-run", "--json",
                "--env-file", str(self.env_file()),
            ])
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["route"], "direct_video")
        self.assertFalse(payload["credentials_ready"])
        self.assertFalse(payload["delivered"])

    def test_dry_run_large_uses_presigned_link(self) -> None:
        video = self.tmp / "large.mp4"
        with video.open("wb") as handle:
            handle.truncate(49 * 1024 * 1024)
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "",
                                          "TELEGRAM_ADMIN_ID": ""}, clear=False):
            code, out, _ = self.run_main([
                "--video", str(video), "--dry-run", "--json",
                "--env-file", str(self.env_file()),
            ])
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["route"], "r2_presigned_link")
        self.assertNotIn("X-Amz-Signature", out)

    def test_missing_credentials_skip_with_zero_exit(self) -> None:
        video = self.tmp / "reel.mp4"
        video.write_bytes(b"0" * 1024)
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "",
                                          "TELEGRAM_ADMIN_ID": ""}, clear=False):
            code, out, _ = self.run_main([
                "--video", str(video), "--env-file", str(self.env_file()),
            ])
        self.assertEqual(code, 0)
        self.assertIn("SKIP", out)

        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "",
                                          "TELEGRAM_ADMIN_ID": ""}, clear=False):
            code, _, _ = self.run_main([
                "--video", str(video), "--env-file", str(self.env_file()),
                "--require-credentials",
            ])
        self.assertEqual(code, 1)

    def test_redaction_hides_bot_token_and_presigned_url(self) -> None:
        token = "123456789:AAExampleTokenValueThatMustNotLeak"
        telegram_notify.register_secret(token)
        url = telegram_notify.presign_master(
            {
                "R2_ENDPOINT": ENDPOINT,
                "R2_BUCKET": BUCKET,
                "R2_ACCESS_KEY_ID": ACCESS_KEY,
                "R2_SECRET_ACCESS_KEY": SECRET_KEY,
            },
            "render-jobs/job-1/output/master.mp4", 3600,
        )
        message = f"bot{token} sent {url}"
        cleaned = telegram_notify.redact(message)
        self.assertNotIn(token, cleaned)
        self.assertNotIn("X-Amz-Signature", cleaned)
        self.assertNotIn(SECRET_KEY, cleaned)
        self.assertIn("bot<redacted>", cleaned)
        self.assertIn("?<redacted>", cleaned)

    def test_caption_has_metadata_and_escapes_html(self) -> None:
        caption = telegram_notify.build_caption(
            "job-1", "hyperframes", 400.6, 1920, 1080, 200 * 1024 * 1024, "PASS"
        )
        self.assertIn("job-1", caption)
        self.assertIn("hyperframes", caption)
        self.assertIn("1920x1080", caption)
        self.assertIn("6:41", caption)
        self.assertIn("PASS", caption)
        self.assertIn("&lt;script&gt;", telegram_notify.build_caption(
            "<script>", "raea", 1, 1080, 1920, 1, "PASS"
        ))

    def test_link_message_embeds_link_but_summary_does_not(self) -> None:
        url = telegram_notify.presign_master(
            {
                "R2_ENDPOINT": ENDPOINT,
                "R2_BUCKET": BUCKET,
                "R2_ACCESS_KEY_ID": ACCESS_KEY,
                "R2_SECRET_ACCESS_KEY": SECRET_KEY,
            },
            "render-jobs/job-2/output/master.mp4", 3600,
        )
        message = telegram_notify.build_link_message(
            "job-2", "hyperframes", 400.0, 1920, 1080, 300 * 1024 * 1024,
            "PASS", url, 21600,
        )
        self.assertIn("X-Amz-Signature", message)
        self.assertIn("6 h link", message)
        self.assertIn("QA: <b>PASS</b>", message)

    def test_qa_verdict_reader(self) -> None:
        report = self.tmp / "qa-report.json"
        report.write_text('{"verdict": "fail"}', encoding="utf-8")
        self.assertEqual(telegram_notify.read_qa_verdict(report), "FAIL")
        self.assertEqual(telegram_notify.read_qa_verdict(self.tmp / "absent.json"),
                         "unknown")


# --------------------------------------------------------------------------- #
# generalised render helpers
# --------------------------------------------------------------------------- #
class GeneralisationTests(TempDirTestCase):
    def test_no_hardcoded_home_paths(self) -> None:
        import re
        home_re = re.compile(r"/home/[A-Za-z0-9._-]+/")
        for path in sorted(PIPELINE.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(home_re.search(text), f"{path.name} has a hardcoded home path")

    def test_render_scene_discovers_module_layout(self) -> None:
        module = make_course_module(self.tmp)
        prod = render_scene.resolve_production_dir(module)
        self.assertEqual(prod.name, "_produccion")
        hf = render_scene.resolve_hyperframes_dir(prod)
        self.assertEqual(hf.name, "proyecto-hyperframes")
        manifest = render_scene.load_manifest(prod / "scene-frames.json")
        self.assertEqual(render_scene.select_scenes(manifest, ""), ["scene-01-intro",
                                                                   "scene-02-body"])
        self.assertEqual(render_scene.select_scenes(manifest, "scene-02-body"),
                         ["scene-02-body"])
        with self.assertRaises(render_scene.RenderError):
            render_scene.select_scenes(manifest, "nope")

    def test_scene_index_uses_manifest_branding(self) -> None:
        module = make_course_module(self.tmp)
        manifest = render_scene.load_manifest(
            module / "_produccion" / "scene-frames.json"
        )
        label, title = render_scene.module_branding(manifest, module)
        self.assertEqual(title, "Test Module")
        html = render_scene.build_single_scene_index(
            manifest["scenes"][0], manifest["scenes"], 60.0, label, title
        )
        self.assertIn("Test Module", html)
        self.assertIn('data-composition-id="scene-01-intro"', html)
        self.assertIn('data-composition-src="compositions/scene-01-intro.html"', html)
        self.assertIn("scaleX: 0.00000000", html)
        self.assertNotIn("Apps y Ecosistemas", html)

    def test_assemble_default_output_is_module_named(self) -> None:
        args = assemble_master.build_parser().parse_args(["--module-dir", "/tmp/x"])
        self.assertIsNone(args.out)
        self.assertFalse(args.require_sfx)

    def test_render_reel_patches_legacy_sfx_dir(self) -> None:
        text = 'from pathlib import Path\nSFX_DIR = Path("/legacy/earshot-film-kit")\n'
        patched = render_reel.patch_mix_script(text, Path("/ci/sfx-kit"))
        self.assertIn('SFX_DIR = Path("/ci/sfx-kit")', patched)
        self.assertNotIn("/legacy/earshot-film-kit", patched)
        self.assertEqual(render_reel.patch_mix_script("x = 1\n", Path("/kit")), "x = 1\n")

    def test_render_reel_detects_ci_sfx_kit(self) -> None:
        reel, kit = make_reel_project(self.tmp)
        local = reel / "_ci_sfx" / "earshot-film-kit"
        local.mkdir(parents=True)
        (local / "impact.wav").write_bytes(b"wav")
        self.assertEqual(render_reel.detect_sfx_kit(reel), local.resolve())
        self.assertEqual(render_reel.detect_sfx_kit(reel, explicit=kit), kit.resolve())

    def test_render_reel_normalizes_media_symlink(self) -> None:
        reel, _ = make_reel_project(self.tmp)
        self.assertEqual(render_reel.normalize_media_symlink(reel),
                         "normalized:media->assets")
        self.assertEqual(os.readlink(reel / "media"), "assets")

    def test_telegram_cli_secrets_never_printed_in_dry_run(self) -> None:
        video = self.tmp / "clip.mp4"
        video.write_bytes(b"0" * 2048)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {
            "TELEGRAM_BOT_TOKEN": "123456789:AAExampleTokenThatMustNotLeak",
            "TELEGRAM_ADMIN_ID": "42",
        }, clear=False), redirect_stdout(out):
            code = telegram_notify.main([
                "--video", str(video), "--dry-run", "--json",
                "--env-file", str(self.tmp / "missing.env"),
            ])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out.getvalue())["credentials_ready"])
        self.assertNotIn("AAExampleTokenThatMustNotLeak", out.getvalue())


# --------------------------------------------------------------------------- #
# carousel renderer
# --------------------------------------------------------------------------- #
class CarouselRenderTests(TempDirTestCase):
    def test_detect_frame_count_and_layout(self) -> None:
        carousel = make_carousel_project(self.tmp, frames=9)
        self.assertEqual(render_carousel.detect_frame_count(carousel), 9)
        (carousel / "edit.tsx").write_text("export const TOTAL = 12;\n", encoding="utf-8")
        self.assertEqual(render_carousel.detect_frame_count(carousel), 12)
        (carousel / "edit.tsx").write_text("const x = 1;\n", encoding="utf-8")
        self.assertIsNone(render_carousel.detect_frame_count(carousel))
        self.assertEqual(render_carousel.grid_layout(7), (4, 2))
        self.assertEqual(render_carousel.grid_layout(9), (4, 3))
        with self.assertRaises(render_carousel.CarouselError):
            render_carousel.grid_layout(13)
        self.assertEqual(render_carousel.parse_frames(None, 9), 9)
        self.assertEqual(render_carousel.parse_frames(5, 9), 5)
        self.assertEqual(render_carousel.parse_frames(None, None), 7)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_slide_verification_rejects_wrong_resolution(self) -> None:
        png = make_solid_png(self.tmp / "small.png", 100, 100)
        with self.assertRaises(render_carousel.CarouselError):
            render_carousel.normalize_slides([png], self.tmp / "out")

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_render_frames_falls_back_to_per_frame(self) -> None:
        carousel = make_carousel_project(self.tmp, frames=2)
        png = make_solid_png(self.tmp / "plate.png", 1080, 1350)
        bin_dir = self.tmp / "bin"
        write_fake_raea(bin_dir, png)
        env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_RAEA_PNG": str(png),
            "FAKE_RAEA_SINGLE": "1",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            stills = render_carousel.render_frames(carousel, 2, self.tmp / "frames")
        self.assertEqual([path.name for path in stills],
                         ["frame-00000.png", "frame-00001.png"])

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_main_renders_slides_grid_preview_and_report(self) -> None:
        carousel = make_carousel_project(self.tmp, frames=3)
        png = make_solid_png(self.tmp / "plate.png", 1080, 1350)
        bin_dir = self.tmp / "bin"
        write_fake_raea(bin_dir, png)
        out_dir = self.tmp / "out"
        env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_RAEA_PNG": str(png),
        }
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), redirect_stdout(stdout):
            code = render_carousel.main([
                "--carousel-dir", str(carousel), "--out-dir", str(out_dir),
                "--frames", "3", "--slide-duration", "0.2", "--ci-quiet",
            ])
        self.assertEqual(code, 0)
        for index in (1, 2, 3):
            slide = out_dir / f"slide-{index:02d}.jpg"
            self.assertTrue(slide.is_file())
            self.assertEqual(render_carousel.probe_dimensions(slide), (1080, 1350))
        grid = out_dir / "preview-grid.jpg"
        preview = out_dir / "preview.mp4"
        self.assertEqual(render_carousel.probe_dimensions(grid), (1440, 900))
        self.assertEqual(render_carousel.probe_dimensions(preview), (1080, 1350))
        self.assertAlmostEqual(render_carousel.probe_duration(preview), 0.6, places=2)
        report_text = (out_dir / "qa-report.json").read_text(encoding="utf-8")
        report = json.loads(report_text)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["slide_count"], 3)
        self.assertEqual(report["preview"]["width"], 1080)
        self.assertEqual(report["preview"]["height"], 1350)
        self.assertNotIn(str(carousel), report_text)
        self.assertNotIn(str(carousel), stdout.getvalue())
        self.assertIn("frames=3", stdout.getvalue())


# --------------------------------------------------------------------------- #
# story renderer
# --------------------------------------------------------------------------- #
class StoryRenderTests(TempDirTestCase):
    def test_detects_shared_assets_and_source(self) -> None:
        story, assets, kit, video = make_story_project(self.tmp)
        text = render_story.read_story_script(story)
        self.assertEqual(render_story.detect_source_video(story, text),
                         video.resolve())
        self.assertEqual(render_story.detect_assets_root(story, text),
                         assets.resolve())
        self.assertEqual(render_story.detect_sfx_kit(story, text), kit.resolve())

    def test_patch_uses_environment_and_ci_bundles(self) -> None:
        story, assets, kit, video = make_story_project(self.tmp)
        ci_source = story / "_ci_source" / "video.mp4"
        ci_source.parent.mkdir(parents=True)
        shutil.copyfile(video, ci_source)
        ci_font = story / "_ci_assets" / "fonts" / "montserrat-600.ttf"
        ci_font.parent.mkdir(parents=True)
        ci_font.write_bytes(b"font")
        ci_sfx = story / "_ci_sfx" / "earshot-film-kit" / "impact.wav"
        ci_sfx.parent.mkdir(parents=True)
        ci_sfx.write_bytes(b"wav")

        text = render_story.read_story_script(story)
        patched = render_story.patch_story_script(
            text, story, None, None, None,
            self.tmp / "master.mp4", self.tmp / "grid.jpg",
        )
        self.assertIn("import os as _castiario_os", patched)
        for env_name in ("CASTIARIO_SOURCE_VIDEO", "CASTIARIO_ASSETS_ROOT",
                         "CASTIARIO_SFX_DIR", "CASTIARIO_OUT_MP4",
                         "CASTIARIO_GRID_JPG"):
            self.assertIn(env_name, patched)
        self.assertIn(str(ci_source), patched)
        self.assertIn(str(story / "_ci_assets"), patched)
        self.assertIn(str(story / "_ci_sfx" / "earshot-film-kit"), patched)
        self.assertNotIn(str(assets), patched)
        self.assertNotIn(str(kit), patched)

    def test_supports_ci_work_flag(self) -> None:
        self.assertTrue(render_story.supports_ci_work("parser.add('--ci-work')"))
        self.assertTrue(render_story.supports_ci_work("ci_work = 1"))
        self.assertFalse(render_story.supports_ci_work("print('hello')"))

    def test_run_story_honours_environment_contract(self) -> None:
        story, assets, kit, video = make_story_project(self.tmp)
        (story / "build_story.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "out = Path(os.environ['CASTIARIO_OUT_MP4'])\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_bytes(b'portable-mp4')\n"
            "grid = Path(os.environ['CASTIARIO_GRID_JPG'])\n"
            "grid.write_bytes(b'portable-grid')\n"
            "assert Path(os.environ['CASTIARIO_STORY_DIR']).name == 'story-project'\n"
            "assert os.environ['CASTIARIO_SOURCE_VIDEO'].endswith('source-video.mp4')\n"
            "assert os.environ['CASTIARIO_ASSETS_ROOT'].endswith('assets')\n"
            "assert os.environ['CASTIARIO_SFX_DIR'].endswith('earshot-film-kit')\n",
            encoding="utf-8",
        )
        out = self.tmp / "master.mp4"
        grid = self.tmp / "preview-grid.jpg"
        info = render_story.run_story(story, out, grid, video, assets, kit)
        self.assertEqual(out.read_bytes(), b"portable-mp4")
        self.assertEqual(grid.read_bytes(), b"portable-grid")
        self.assertTrue(info["grid"])
        self.assertEqual(info["bytes"], len(b"portable-mp4"))

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_run_story_extracts_grid_when_script_does_not_write_one(self) -> None:
        story, _, _, _ = make_story_project(self.tmp)
        video = self.tmp / "real-story.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=0x070a10:s=1080x1920:r=30",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
             "-t", "1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", str(video)],
            check=True,
        )
        (story / "build_story.py").write_text(
            "import os, shutil\n"
            "from pathlib import Path\n"
            "out = Path(os.environ['CASTIARIO_OUT_MP4'])\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "shutil.copyfile(os.environ['FAKE_STORY_MP4'], out)\n",
            encoding="utf-8",
        )
        out = self.tmp / "master.mp4"
        grid = self.tmp / "preview-grid.jpg"
        with mock.patch.dict(os.environ, {"FAKE_STORY_MP4": str(video)}, clear=False):
            info = render_story.run_story(story, out, grid)
        self.assertTrue(info["grid"])
        self.assertTrue(grid.is_file())
        self.assertEqual(render_story.probe_dimensions(grid), (1080, 1280))


# --------------------------------------------------------------------------- #
# carousel / story dispatch
# --------------------------------------------------------------------------- #
class CarouselStoryDispatchTests(TempDirTestCase):
    def test_carousel_frames_and_media_status(self) -> None:
        carousel = make_carousel_project(self.tmp, frames=9)
        self.assertEqual(dispatch.detect_carousel_frames(carousel), 9)
        self.assertEqual(dispatch.media_symlink_status(carousel),
                         "would-normalize:media->assets")

    def test_carousel_list_dereferences_brand_kit(self) -> None:
        carousel = make_carousel_project(self.tmp)
        arcs = [arc for arc, _ in dispatch.build_carousel_file_list(carousel)]
        self.assertIn("carousel/edit.tsx", arcs)
        self.assertIn("carousel/components/castiario-kit.tsx", arcs)
        self.assertIn("carousel/components/tokens.ts", arcs)
        self.assertIn("carousel/assets/fonts/montserrat-400.ttf", arcs)
        self.assertIn("carousel/assets/logos/icon-512.png", arcs)
        self.assertIn("carousel/assets/brand-icons/openai.png", arcs)
        self.assertFalse(any(arc.startswith("carousel/out/") for arc in arcs))
        self.assertNotIn("carousel/media", arcs)
        self.assertFalse(any(arc.endswith(".mp4") for arc in arcs))

    def test_carousel_pack_is_link_free(self) -> None:
        carousel = make_carousel_project(self.tmp)
        entries = dispatch.build_carousel_file_list(carousel)
        packed = dispatch.pack_bundle(entries, self.tmp / "carousel.tar.gz")
        dest = self.tmp / "unpacked"
        ci_job.unpack_archive(packed, dest)
        self.assertFalse(any(path.is_symlink() for path in dest.rglob("*")))
        kit = dest / "carousel" / "components" / "castiario-kit.tsx"
        self.assertTrue(kit.is_file())
        self.assertEqual(kit.read_text(encoding="utf-8"), "export const kit = 1;\n")
        self.assertTrue((dest / "carousel" / "assets" / "fonts"
                         / "montserrat-400.ttf").is_file())
        self.assertFalse((dest / "carousel" / "out").exists())
        self.assertFalse((dest / "carousel" / "media").exists())

    def test_carousel_dry_run_reports_total_frames(self) -> None:
        carousel = make_carousel_project(self.tmp, frames=9)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = dispatch.main(["carousel", str(carousel), "--dry-run"])
        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("render-carousel.yml", text)
        self.assertIn("frames      9 (edit.tsx TOTAL)", text)
        self.assertIn("dry-run     no upload, no dispatch", text)

    def test_story_list_bundles_shared_references(self) -> None:
        story, _, _, _ = make_story_project(self.tmp)
        arcs = [arc for arc, _ in dispatch.build_story_file_list(story)]
        self.assertIn("story/build_story.py", arcs)
        self.assertIn("story/components/panel.tsx", arcs)
        self.assertIn("story/_ci_source/video.mp4", arcs)
        self.assertIn("story/_ci_assets/fonts/montserrat-600.ttf", arcs)
        self.assertIn("story/_ci_assets/logos/icon-512.png", arcs)
        self.assertIn("story/_ci_assets/bgm/bgm.mp3", arcs)
        self.assertIn("story/_ci_sfx/earshot-film-kit/impact.wav", arcs)
        self.assertFalse(any("story/out/" in arc for arc in arcs))
        self.assertFalse(any(arc.endswith(".mp4") and not arc.endswith("video.mp4")
                             for arc in arcs))

    def test_story_dry_run_bundles_references(self) -> None:
        story, _, _, _ = make_story_project(self.tmp)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = dispatch.main(["story", str(story), "--dry-run"])
        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("render-story.yml", text)
        self.assertIn("source      bundled", text)
        self.assertIn("assets      bundled", text)
        self.assertIn("sfx kit     bundled", text)

    def test_ci_job_resolves_bundle_roots(self) -> None:
        bundle = self.tmp / "bundle"
        (bundle / "carousel").mkdir(parents=True)
        (bundle / "carousel" / "edit.tsx").write_text("const TOTAL = 2;\n",
                                                        encoding="utf-8")
        (bundle / "story").mkdir()
        (bundle / "story" / "build_story.py").write_text("print(1)\n",
                                                           encoding="utf-8")
        self.assertEqual(ci_job.resolve_carousel_dir(bundle),
                         (bundle / "carousel").resolve())
        self.assertEqual(ci_job.resolve_story_dir(bundle),
                         (bundle / "story").resolve())


# --------------------------------------------------------------------------- #
# pull
# --------------------------------------------------------------------------- #
class FakeR2Client:
    def __init__(self, keys: list[str], payload: bytes = b"data") -> None:
        self.keys = keys
        self.payload = payload

    def list_objects(self, prefix: str = "", timeout: int = 120) -> list[dict]:
        return [{"key": key} for key in self.keys if key.startswith(prefix)]

    def head(self, key: str, timeout: int = 60) -> dict | None:
        return {"size": len(self.payload)} if key in self.keys else None

    def get_file(self, key: str, dest: Path, timeout: int = 3600) -> dict:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.payload)
        return {"size": len(self.payload), "sha256": "0" * 64}


class PullTests(TempDirTestCase):
    def test_pull_downloads_every_carousel_output(self) -> None:
        keys = [
            "render-jobs/job-1/output/slide-01.jpg",
            "render-jobs/job-1/output/slide-02.jpg",
            "render-jobs/job-1/output/preview-grid.jpg",
            "render-jobs/job-1/output/preview.mp4",
            "render-jobs/job-1/output/qa-report.json",
            "render-jobs/job-1/output/keyframes/reel-kf01.jpg",
            "render-jobs/job-1/input.tar.zst",
        ]
        client = FakeR2Client(keys)
        dest = self.tmp / "pull"
        with mock.patch.object(dispatch.r2_storage.R2Client, "from_env",
                               return_value=client):
            code = dispatch.command_pull(Namespace(
                job_id="job-1", dest=dest, env_file=None,
                include_report=True, include_keyframes=True,
            ))
        self.assertEqual(code, 0)
        for name in ("slide-01.jpg", "slide-02.jpg", "preview-grid.jpg",
                     "preview.mp4", "qa-report.json", "keyframes/reel-kf01.jpg"):
            self.assertTrue((dest / name).is_file(), name)
        self.assertFalse((dest / "input.tar.zst").exists())

    def test_pull_falls_back_to_master_when_listing_is_empty(self) -> None:
        client = FakeR2Client(["render-jobs/job-2/output/master.mp4"])
        client.list_objects = lambda prefix="", timeout=120: []  # type: ignore[method-assign]
        dest = self.tmp / "fallback"
        with mock.patch.object(dispatch.r2_storage.R2Client, "from_env",
                               return_value=client):
            code = dispatch.command_pull(Namespace(
                job_id="job-2", dest=dest, env_file=None,
                include_report=False, include_keyframes=False,
            ))
        self.assertEqual(code, 0)
        self.assertTrue((dest / "master.mp4").is_file())


# --------------------------------------------------------------------------- #
# workflows
# --------------------------------------------------------------------------- #
class WorkflowTests(unittest.TestCase):
    def load_yaml(self, path: Path) -> dict | None:
        try:
            import yaml  # type: ignore
        except ImportError:  # pragma: no cover - PyYAML is optional
            return None
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def trigger(self, data: dict) -> dict:
        return data.get("on") or data.get(True) or {}

    def test_workflow_files_exist(self) -> None:
        for name in ("render-course.yml", "render-reel.yml",
                     "render-carousel.yml", "render-story.yml"):
            self.assertTrue((WORKFLOWS / name).is_file(), name)

    def test_workflows_are_valid_yaml_with_expected_jobs(self) -> None:
        for name, jobs in (("render-course.yml", {"plan", "render-scene", "assemble"}),
                           ("render-reel.yml", {"render"}),
                           ("render-carousel.yml", {"render"}),
                           ("render-story.yml", {"render"})):
            path = WORKFLOWS / name
            data = self.load_yaml(path)
            if data is None:  # pragma: no cover
                self.skipTest("PyYAML is not installed")
            self.assertEqual(data["name"][:6], "Render")
            self.assertEqual(self.trigger(data)["workflow_dispatch"]["inputs"]["job_id"]
                             ["required"], True)
            self.assertEqual(set(data["jobs"]), jobs)
            self.assertEqual(data["permissions"], {"contents": "read"})

    def test_workflows_never_upload_artifacts(self) -> None:
        for path in WORKFLOWS.glob("*.yml"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("upload-artifact", text)
            self.assertNotIn("actions/download-artifact", text)

    def test_workflows_always_clean_the_workspace(self) -> None:
        for path in WORKFLOWS.glob("*.yml"):
            text = path.read_text(encoding="utf-8")
            self.assertIn("if: always()", text)
            self.assertIn("rm -rf /tmp/render-work", text)

    def test_course_matrix_uses_plan_outputs(self) -> None:
        text = (WORKFLOWS / "render-course.yml").read_text(encoding="utf-8")
        self.assertIn("fromJson(needs.plan.outputs.scenes)", text)
        self.assertIn("fail-fast: false", text)
        self.assertIn("--ci-quiet", text)
        self.assertIn("--extract-keyframes", text)
        self.assertIn("--reuse-job", text)
        self.assertIn("secrets.R2_SECRET_ACCESS_KEY", text)
        self.assertNotIn("R2_SECRET_ACCESS_KEY=", text)

    def test_reel_workflow_sets_vulkan_and_installs_raea(self) -> None:
        text = (WORKFLOWS / "render-reel.yml").read_text(encoding="utf-8")
        self.assertIn("VK_ICD_FILENAMES", text)
        self.assertIn("lvp_icd", text)
        self.assertIn("https://raea.io/install", text)
        self.assertIn("mesa-vulkan-drivers", text)
        self.assertIn("raea-linux-x64-", text)
        self.assertIn("xvfb-run", text)
        self.assertIn("--keyframes-dir", text)
        self.assertIn("sendVideo", (ROOT / "pipeline" / "telegram_notify.py")
                      .read_text(encoding="utf-8"))

    def test_carousel_workflow_uses_lavapipe_and_uploads_previews(self) -> None:
        text = (WORKFLOWS / "render-carousel.yml").read_text(encoding="utf-8")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertIn("lvp_icd", text)
        self.assertIn("VK_ICD_FILENAMES", text)
        self.assertIn("raea-linux-x64-v2", text)
        self.assertIn("xvfb-run", text)
        self.assertIn("render_carousel.py", text)
        self.assertIn('--frames "${{ inputs.frames }}"', text)
        self.assertIn("preview.mp4", text)
        self.assertIn("preview-grid.jpg", text)
        self.assertIn("qa-report.json", text)
        self.assertIn("upload-dir", text)
        self.assertIn("send_telegram", text)
        self.assertNotIn("actions/upload-artifact", text)
        self.assertIn("if: always()", text)
        self.assertIn("rm -rf /tmp/render-work", text)

    def test_story_workflow_installs_pillow_and_runs_qa(self) -> None:
        text = (WORKFLOWS / "render-story.yml").read_text(encoding="utf-8")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertIn("python3-pil", text)
        self.assertIn("ffmpeg", text)
        self.assertIn("zstd", text)
        self.assertIn("render_story.py", text)
        self.assertIn("qa_media.py", text)
        self.assertIn("--profile reel", text)
        self.assertIn("master.mp4", text)
        self.assertIn("preview-grid.jpg", text)
        self.assertIn("qa-report.json", text)
        self.assertIn("send_telegram", text)
        self.assertNotIn("actions/upload-artifact", text)
        self.assertIn("if: always()", text)
        self.assertIn("rm -rf /tmp/render-work", text)

    def test_voice_workflow_supports_all_engines_and_caches(self) -> None:
        path = WORKFLOWS / "clone-voice.yml"
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        self.assertIn("permissions:\n  contents: read", text)
        self.assertIn("qwen3-0.6b", text)
        self.assertIn("qwen3-1.7b", text)
        self.assertIn("fish-s2-pro", text)
        self.assertIn("zonos3-mini", text)
        self.assertIn("Zyphra/ZONOS3-Mini-hf", text)
        self.assertIn("audio8-realistic-air", text)
        self.assertIn("Edge0/Audio8-TTS-Realistic-Air", text)
        self.assertIn("voxcpm2", text)
        self.assertIn("openbmb/VoxCPM2", text)
        self.assertIn("VOXCPM2_LOCAL_DIR", text)
        self.assertIn("Download VoxCPM2 weights", text)
        self.assertIn("torch==2.8.0", text)
        self.assertIn("transformers==4.57.3", text)
        self.assertIn("Qwen/Qwen3-TTS-12Hz-0.6B-Base", text)
        self.assertIn("Qwen/Qwen3-TTS-12Hz-1.7B-Base", text)
        self.assertIn("https://github.com/rodrigomatta/s2.cpp.git", text)
        self.assertIn("cmake --build build --target s2 --parallel 4", text)
        self.assertIn("s2-pro-q4_k_m.gguf", text)
        self.assertIn("s2-cpp-bin-", text)
        self.assertIn("s2-pro-gguf-", text)
        self.assertIn("needs.plan.outputs.backend == 'qwen3'", text)
        self.assertIn("needs.plan.outputs.backend == 'fish-s2-pro'", text)
        self.assertIn("needs.plan.outputs.backend == 'zonos3'", text)
        self.assertIn("needs.plan.outputs.backend == 'audio8'", text)
        self.assertIn("needs.plan.outputs.backend == 'voxcpm2'", text)
        self.assertIn("fromJson(needs.plan.outputs.shards)", text)
        self.assertIn("max-parallel: 16", text)
        self.assertIn("fail-fast: false", text)
        self.assertIn("download-dir", text)
        self.assertIn("--threads 4", text)
        self.assertIn("upload-dir", text)
        self.assertNotIn("actions/upload-artifact", text)
        self.assertIn("if: always()", text)
        self.assertIn("rm -rf /tmp/render-work", text)
        data = self.load_yaml(path)
        if data is not None:
            inputs = self.trigger(data)["workflow_dispatch"]["inputs"]
            self.assertEqual(
                inputs["tts_engine"]["options"],
                ["qwen3-0.6b", "qwen3-1.7b", "fish-s2-pro", "zonos3-mini", "audio8-realistic-air", "voxcpm2"],
            )
            self.assertEqual(inputs["tts_engine"]["default"], "qwen3-0.6b")
            self.assertEqual(set(data["jobs"]), {"plan", "synth-shard", "assemble"})
            self.assertEqual(
                data["jobs"]["synth-shard"]["strategy"]["max-parallel"], 16
            )

    def test_secrets_are_never_written_to_the_console(self) -> None:
        for path in list(WORKFLOWS.glob("*.yml")) + list(PIPELINE.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("echo $R2_SECRET", text)
            self.assertNotIn("print(secrets", text)


class VoiceCloneTests(TempDirTestCase):
    def test_resolve_engine_and_model_handles_all_three_profiles_and_legacy(self) -> None:
        self.assertEqual(
            clone_voice.resolve_engine_and_model("qwen3-0.6b", ""),
            ("qwen3-0.6b", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
        )
        self.assertEqual(
            clone_voice.resolve_engine_and_model("qwen3-1.7b", ""),
            ("qwen3-1.7b", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
        )
        self.assertEqual(
            clone_voice.resolve_engine_and_model("fish-s2-pro", ""),
            ("fish-s2-pro", "rodrigomt/s2-pro-gguf/s2-pro-q4_k_m.gguf"),
        )
        self.assertEqual(
            clone_voice.resolve_engine_and_model("zonos3-mini", ""),
            ("zonos3-mini", "Zyphra/ZONOS3-Mini-hf"),
        )
        self.assertEqual(
            clone_voice.resolve_engine_and_model("audio8-realistic-air", ""),
            ("audio8-realistic-air", "Edge0/Audio8-TTS-Realistic-Air"),
        )
        self.assertEqual(
            clone_voice.resolve_engine_and_model("voxcpm2", ""),
            ("voxcpm2", "openbmb/VoxCPM2"),
        )
        # Legacy caller passing only --model-id with 1.7B keeps working.
        self.assertEqual(
            clone_voice.resolve_engine_and_model("qwen3-0.6b", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
            ("qwen3-1.7b", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
        )
        with self.assertRaises(clone_voice.VoiceCloneError):
            clone_voice.resolve_engine_and_model("unknown-engine", "")

    def test_voice_dispatch_dry_run_all_three_engines(self) -> None:
        voice_dir = self.tmp / "voice-in"
        voice_dir.mkdir()
        dialogue = voice_dir / "dialogue.json"
        dialogue.write_text(
            json.dumps({"module": "demo", "lines": [{"id": "L01", "text": "Hola."}]}),
            encoding="utf-8",
        )
        ref_wav = voice_dir / "ref.wav"
        ref_wav.write_bytes(b"RIFF0000WAVEfmt ")
        ref_txt = voice_dir / "ref.txt"
        ref_txt.write_text("Muestra de voz.", encoding="utf-8")

        cases = [
            ("qwen3-0.6b", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", False),
            ("qwen3-1.7b", "Qwen/Qwen3-TTS-12Hz-1.7B-Base", False),
            ("fish-s2-pro", "rodrigomt/s2-pro-gguf/s2-pro-q4_k_m.gguf", True),
            ("zonos3-mini", "Zyphra/ZONOS3-Mini-hf", False),
            ("audio8-realistic-air", "Edge0/Audio8-TTS-Realistic-Air", False),
            ("voxcpm2", "openbmb/VoxCPM2", False),
        ]
        for engine, expected_model, expect_research_note in cases:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dispatch.main([
                    "voice", str(dialogue),
                    "--ref-audio", str(ref_wav),
                    "--ref-text", str(ref_txt),
                    "--engine", engine,
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn(f"engine      {engine}", out)
            self.assertIn(f"model       {expected_model}", out)
            if expect_research_note:
                self.assertIn("Fish Audio Research License", out)

    def test_zonos3_language_code_maps_spanish_names_and_locales(self) -> None:
        self.assertEqual(clone_voice.zonos3_language_code("Spanish"), "es")
        self.assertEqual(clone_voice.zonos3_language_code("es-MX"), "es")
        self.assertEqual(clone_voice.zonos3_language_code("es_ES"), "es")
        self.assertEqual(clone_voice.zonos3_language_code("English"), "en_us")
        self.assertEqual(clone_voice.zonos3_language_code("Portuguese"), "pt_br")
        self.assertEqual(clone_voice.zonos3_language_code("en_us"), "en_us")

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe required for audio normalization test")
    def test_fish_s2_backend_synthesizes_multiline_with_cli_save_voice_and_warm_server(self) -> None:
        voice_dir = self.tmp / "voice"
        voice_dir.mkdir()
        (voice_dir / "dialogue.json").write_text(
            json.dumps({
                "module": "test-fish",
                "lines": [
                    {"id": "L01", "scene": "s01", "text": "Primera linea de prueba.", "pause_ms": 200},
                    {"id": "L02", "scene": "s02", "text": "Segunda linea usando servidor.", "pause_ms": 0},
                ],
            }),
            encoding="utf-8",
        )
        (voice_dir / "ref.wav").write_bytes(b"RIFF0000WAVEfmt ")
        (voice_dir / "ref.txt").write_text("Voz de referencia limpia.", encoding="utf-8")

        fake_bin_dir = self.tmp / "s2-bin"
        fake_bin_dir.mkdir()
        fake_model = self.tmp / "s2-pro-q4_k_m.gguf"
        fake_model.write_bytes(b"GGUF")
        fake_tok = fake_bin_dir / "tokenizer.json"
        fake_tok.write_text("{}", encoding="utf-8")
        server_hits_log = self.tmp / "server-hits.txt"

        fake_s2 = fake_bin_dir / "s2"
        fake_s2.write_text(
            f"""#!{sys.executable}
import http.server, io, math, pathlib, struct, sys, wave

def make_wav_bytes():
    buf = io.BytesIO()
    sr = 24000
    n = int(sr * 0.55)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        w.writeframes(bytes(frames))
    return buf.getvalue()

args = sys.argv[1:]
if "--server" in args:
    port = int(args[args.index("--port") + 1])
    log_path = pathlib.Path({str(server_hits_log)!r})
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            assert self.path == "/generate", self.path
            assert b"castiario-ref" in body, "expected saved voice id in server request"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write("HIT\\n")
            data = make_wav_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, *a):
            pass
    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
else:
    assert "--threads" in args
    assert args[args.index("--threads") + 1] == "4"
    out_path = pathlib.Path(args[args.index("--output") + 1])
    out_path.write_bytes(make_wav_bytes())
    if "--save-voice" in args:
        vdir = pathlib.Path(args[args.index("--voice-dir") + 1])
        vid = args[args.index("--voice") + 1]
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / f"{{vid}}.s2voice").write_bytes(b"S2V1")
""",
            encoding="utf-8",
        )
        fake_s2.chmod(0o755)

        out_dir = self.tmp / "out"
        report = clone_voice.synthesize_dialogue(
            voice_dir=voice_dir,
            out_dir=out_dir,
            engine="fish-s2-pro",
            threads=4,
            s2_bin=fake_s2,
            s2_model=fake_model,
            s2_tokenizer=fake_tok,
            ci_quiet=True,
        )
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["engine"], "fish-s2-pro-cpp")
        self.assertEqual(report["tts_profile"], "fish-s2-pro")
        self.assertEqual(report["threads"], 4)
        self.assertEqual(report["lines"], 2)
        self.assertTrue((out_dir / "voiceover.mp3").is_file())
        self.assertTrue((out_dir / "lines" / "L01.mp3").is_file())
        self.assertTrue((out_dir / "lines" / "L02.mp3").is_file())
        timeline = json.loads((out_dir / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(timeline["tts_profile"], "fish-s2-pro")
        self.assertEqual(len(timeline["lines"]), 2)
        self.assertEqual(server_hits_log.read_text(encoding="utf-8").splitlines(), ["HIT"])

    def test_plan_voice_shards_balances_load_and_respects_cap(self) -> None:
        voice_dir = self.tmp / "voice-plan"
        voice_dir.mkdir()
        lines = [
            {"id": f"L{i:02d}", "scene": f"s{(i - 1) // 5 + 1}", "text": "x" * (40 + (i % 7) * 30)}
            for i in range(1, 31)
        ]
        (voice_dir / "dialogue.json").write_text(
            json.dumps({"module": "big-mod", "lines": lines}),
            encoding="utf-8",
        )
        plan = clone_voice.plan_voice_shards(voice_dir, max_shards=16)
        self.assertEqual(plan["line_count"], 30)
        self.assertEqual(plan["shard_count"], 16)
        covered = [lid for s in plan["shards"] for lid in s["lines"].split(",")]
        self.assertEqual(sorted(covered), sorted(f"L{i:02d}" for i in range(1, 31)))

        # 5 lines fit 1-per-shard
        (voice_dir / "dialogue.json").write_text(
            json.dumps({"module": "reel-5", "lines": lines[:5]}),
            encoding="utf-8",
        )
        small = clone_voice.plan_voice_shards(voice_dir, max_shards=16)
        self.assertEqual(small["shard_count"], 5)

    def test_ci_job_download_directory_round_trip(self) -> None:
        client = FakeR2Client([
            "render-jobs/j1/shards/L01.mp3",
            "render-jobs/j1/shards/L01.meta.json",
            "render-jobs/j1/other/skip.txt",
        ], payload=b"DATA")
        dest = self.tmp / "dl"
        written = ci_job.download_directory("render-jobs/j1/shards", dest, client=client)
        self.assertEqual(len(written), 2)
        self.assertTrue((dest / "L01.mp3").is_file())
        self.assertTrue((dest / "L01.meta.json").is_file())
        self.assertFalse((dest / "skip.txt").exists())

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe required for shard assembly test")
    def test_shard_synthesis_and_parallel_assemble_end_to_end(self) -> None:
        voice_dir = self.tmp / "voice-matrix"
        voice_dir.mkdir()
        (voice_dir / "dialogue.json").write_text(
            json.dumps({
                "module": "matrix-demo",
                "lines": [
                    {"id": "L01", "scene": "s01", "text": "Linea uno en paralelo.", "pause_ms": 150},
                    {"id": "L02", "scene": "s02", "text": "Linea dos en paralelo.", "pause_ms": 0},
                ],
            }),
            encoding="utf-8",
        )
        (voice_dir / "ref.wav").write_bytes(b"RIFF0000WAVEfmt ")
        (voice_dir / "ref.txt").write_text("Muestra limpia.", encoding="utf-8")

        fake_bin_dir = self.tmp / "s2-matrix-bin"
        fake_bin_dir.mkdir()
        fake_model = self.tmp / "s2-pro-q4_k_m.gguf"
        fake_model.write_bytes(b"GGUF")
        fake_tok = fake_bin_dir / "tokenizer.json"
        fake_tok.write_text("{}", encoding="utf-8")
        fake_s2 = fake_bin_dir / "s2"
        fake_s2.write_text(
            f"""#!{sys.executable}
import io, math, pathlib, struct, sys, wave
args = sys.argv[1:]
out_path = pathlib.Path(args[args.index("--output") + 1])
buf = io.BytesIO()
sr = 24000
with wave.open(buf, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes(b"".join(struct.pack("<h", int(11000 * math.sin(2*math.pi*440*i/sr))) for i in range(int(sr*0.5))))
out_path.write_bytes(buf.getvalue())
""",
            encoding="utf-8",
        )
        fake_s2.chmod(0o755)

        shards_dir = self.tmp / "shards"
        for lid in ("L01", "L02"):
            clone_voice.synthesize_shard(
                voice_dir=voice_dir,
                out_dir=shards_dir,
                shard_lines=[lid],
                engine="fish-s2-pro",
                threads=4,
                s2_bin=fake_s2,
                s2_model=fake_model,
                s2_tokenizer=fake_tok,
                ci_quiet=True,
            )

        out_dir = self.tmp / "assembled"
        report = clone_voice.assemble_dialogue(
            voice_dir=voice_dir,
            shards_dir=shards_dir,
            out_dir=out_dir,
            engine="fish-s2-pro",
            threads=4,
        )
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["mode"], "parallel-matrix")
        self.assertEqual(report["lines"], 2)
        self.assertTrue((out_dir / "voiceover.mp3").is_file())
        tl = json.loads((out_dir / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tl["scenes"]), 2)
        self.assertEqual(tl["scenes"][0]["scene"], "s01")


if __name__ == "__main__":
    unittest.main(verbosity=2)
