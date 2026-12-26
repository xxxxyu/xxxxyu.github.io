"""Checks for the automatically generated web-font subsets."""

from __future__ import annotations

import hashlib
import fnmatch
import json
import re
import tempfile
import tomllib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from scripts import build_font_subsets


REPO_ROOT = Path(__file__).resolve().parents[1]


class FontSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/build_font_subsets.py")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)

    def test_unchanged_subsets_use_the_incremental_manifest(self) -> None:
        manifest_path = REPO_ROOT / ".font-subsets-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        outputs = [REPO_ROOT / path for path in manifest["outputs"]]
        mtimes = {path: path.stat().st_mtime_ns for path in outputs}
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/build_font_subsets.py")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(mtimes, {path: path.stat().st_mtime_ns for path in outputs})

    def test_generated_subsets_cover_all_site_sources(self) -> None:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/build_font_subsets.py"), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_generated_font_urls_match_bytes_and_stylesheet(self) -> None:
        css = build_font_subsets.FONT_CSS.read_text()
        catalog = json.loads(build_font_subsets.FONT_CATALOG.read_text())
        for entry in catalog["fonts"]:
            url, digest = entry["url"].split("?v=")
            path = REPO_ROOT / "static" / url.lstrip("/")
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest()[:12])
            self.assertIn(entry["url"], css)
        self.assertEqual(len(re.findall(r"unicode-range:", css)), len(build_font_subsets.FONT_TARGETS))
        preloaded = {entry["url"].split("?")[0].split("/")[-1] for entry in catalog["fonts"] if entry["preload"]}
        self.assertEqual(preloaded, {"display.woff2", "sans.woff2"})

    def test_coverage_partitions_one_normalized_snapshot(self) -> None:
        points = build_font_subsets.characters_from_texts(["e\u0301 &rarr; 中"])
        self.assertLessEqual(set(range(0x20, 0x7F)), points)
        self.assertIn(ord("é"), points)
        self.assertIn(ord("→"), points)
        self.assertIn(ord("中"), points)
        for target in build_font_subsets.FONT_TARGETS:
            # Partitioning must not read mutable source files a second time.
            with mock.patch.object(build_font_subsets, "source_text_files", side_effect=AssertionError):
                selected = build_font_subsets.target_characters(target, build_font_subsets.Coverage(points, {ord("中")}))
            self.assertEqual(ord("中") in selected, target.cjk)
            self.assertEqual(ord("é") in selected, not target.cjk)

    def test_javascript_modules_are_scanned_for_runtime_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "cities.mjs"
            module.write_text("export const city = 'São Paulo';", encoding="utf-8")
            with (
                mock.patch.object(build_font_subsets, "TEXT_ROOTS", (module.parent,)),
                mock.patch.object(build_font_subsets, "TEXT_FILES", ()),
            ):
                self.assertIn(ord("ã"), build_font_subsets.source_characters().site)

    def test_ui_font_covers_shared_labels_without_pulling_in_article_text(self) -> None:
        fonts = build_font_subsets
        with tempfile.TemporaryDirectory() as directory:
            labels = Path(directory) / "labels.html"
            labels.write_text("中&#x6587;，", encoding="utf-8")
            (labels.parent / "article.md").write_text("文章", encoding="utf-8")
            with (
                mock.patch.object(fonts, "TEXT_ROOTS", (labels.parent,)),
                mock.patch.object(fonts, "TEXT_FILES", ()),
                mock.patch.object(fonts, "UI_SOURCES", {labels}),
            ):
                required = fonts.source_characters()
            self.assertEqual(required.ui, set(map(ord, "中文")))
            self.assertTrue(set(map(ord, "中文章，")) <= required.site)

        ui = next(t for t in fonts.FONT_TARGETS if t.ui_only)
        main = next(t for t in fonts.FONT_TARGETS if t.source == ui.source and not t.ui_only)
        points = fonts.font_codepoints(ui.output)
        self.assertIn(ord("中"), points)
        self.assertEqual(points, fonts.source_characters().ui & fonts.font_codepoints(ui.source))
        self.assertLess(points, fonts.font_codepoints(main.output))
        self.assertLess(ui.output.stat().st_size, main.output.stat().st_size)

    def test_character_changes_invalidate_only_the_matching_font_group(self) -> None:
        fonts = build_font_subsets
        required = fonts.source_characters()
        self.assertIsNone(fonts.stale_targets(fonts.input_fingerprint(required)))
        for point, cjk in ((ord("文"), True), (ord("A"), False)):
            with self.subTest(point=point):
                updated = fonts.Coverage(required.site ^ {point}, required.ui)
                targets = fonts.stale_targets(fonts.input_fingerprint(updated))
                self.assertEqual(targets, tuple(t for t in fonts.FONT_TARGETS if t.cjk == cjk and not t.ui_only))
        # Moving a character to the UI can leave the site-wide character set unchanged.
        updated = fonts.Coverage(required.site, required.ui - {ord("中")})
        targets = fonts.stale_targets(fonts.input_fingerprint(updated))
        self.assertEqual(targets, tuple(t for t in fonts.FONT_TARGETS if t.ui_only))

    def test_cache_repairs_individual_outputs_and_invalidates_on_generator_changes(self) -> None:
        fonts = build_font_subsets
        inputs = fonts.input_fingerprint(fonts.source_characters())
        manifest = fonts.load_manifest()
        target = fonts.FONT_TARGETS[0]
        with mock.patch.object(fonts, "load_manifest", return_value=manifest):
            manifest["outputs"][str(fonts.FONT_CSS.relative_to(REPO_ROOT))] = "stale"
            self.assertEqual(fonts.stale_targets(inputs), ())
            manifest["outputs"][str(target.output.relative_to(REPO_ROOT))] = "stale"
            self.assertEqual(fonts.stale_targets(inputs), (target,))
            manifest["inputs"]["generator_sha256"] = "previous"
            self.assertEqual(fonts.stale_targets(inputs), fonts.FONT_TARGETS)

    def test_failed_atomic_replace_keeps_previous_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "font.woff2"
            path.write_bytes(b"previous")
            with mock.patch.object(Path, "replace", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    build_font_subsets.atomic_write(path, b"new")
            self.assertEqual(path.read_bytes(), b"previous")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_deployment_keeps_generated_fonts_and_excludes_source_fonts(self) -> None:
        config = tomllib.loads((REPO_ROOT / "config.toml").read_text())
        patterns = config["ignored_static"]
        for target in build_font_subsets.FONT_TARGETS:
            for path, excluded in ((target.source, True), (target.output, False)):
                relative = path.relative_to(REPO_ROOT / "static").as_posix()
                with self.subTest(path=relative):
                    self.assertEqual(any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns), excluded)


if __name__ == "__main__":
    unittest.main()
