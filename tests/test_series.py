"""Repository checks for the post-series content convention."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from scripts.build_zh_search_index import split_content


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTENT_ROOT = REPO_ROOT / "content"
BLOG_ROOT = CONTENT_ROOT / "blog"


def content_path(path: Path) -> str:
    """Return the slash-separated path expected by Zola's get_section()."""
    return path.relative_to(CONTENT_ROOT).as_posix()


class PostSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.content = {path: split_content(path) for path in sorted(BLOG_ROOT.rglob("*.md"))}
        cls.front_matter = {path: metadata for path, (metadata, _) in cls.content.items()}
        cls.series_sections = {
            path: metadata
            for path, metadata in cls.front_matter.items()
            if path.name == "_index.md"
            and (
                metadata.get("template") == "series.html"
                or metadata.get("extra", {}).get("series") is True
            )
        }

    def members(self, section: Path) -> list[Path]:
        """Default-language posts physically contained in a series."""
        return [
            path
            for path in self.front_matter
            if path.is_relative_to(section.parent)
            and not path.name.startswith("_index.")
            and not path.name.endswith(".zh.md")
        ]

    def test_series_sections_follow_the_section_convention(self) -> None:
        for section, metadata in self.series_sections.items():
            label = content_path(section)
            with self.subTest(series=label):
                self.assertEqual(metadata.get("template"), "series.html")
                self.assertEqual(metadata.get("page_template"), "blog-page.html")
                self.assertEqual(metadata.get("sort_by"), "weight")
                self.assertIs(metadata.get("transparent"), True)
                self.assertIs(metadata.get("extra", {}).get("series"), True)
                self.assertIsInstance(metadata.get("title"), str)
                self.assertTrue(metadata.get("title", "").strip())
                self.assertIsInstance(metadata.get("description"), str)
                self.assertTrue(metadata.get("description", "").strip())
                translated = section.with_name("_index.zh.md")
                if translated in self.front_matter:
                    self.assertEqual(
                        self.front_matter[translated]["extra"].get("reading_list", False),
                        metadata["extra"].get("reading_list", False),
                    )

    def test_series_members_point_back_to_their_section(self) -> None:
        for section in self.series_sections:
            expected_pointer = content_path(section)
            members = self.members(section)
            with self.subTest(series=expected_pointer):
                self.assertTrue(members, f"{expected_pointer} has no member posts")

            for member in members:
                metadata = self.front_matter[member]
                with self.subTest(member=content_path(member)):
                    self.assertEqual(
                        metadata.get("extra", {}).get("series"),
                        expected_pointer,
                        "Series members must explicitly reference their section",
                    )

    def test_series_pointers_resolve_to_the_containing_series(self) -> None:
        for page, metadata in self.front_matter.items():
            pointer = metadata.get("extra", {}).get("series")
            if not isinstance(pointer, str):
                continue

            target = CONTENT_ROOT / Path(pointer)
            with self.subTest(member=content_path(page), series=pointer):
                self.assertIn(
                    target,
                    self.series_sections,
                    "extra.series must reference an existing series _index.md",
                )
                self.assertTrue(
                    page.is_relative_to(target.parent),
                    "A series member must live below the referenced series directory",
                )

    def test_translated_reading_lists_preserve_order_and_picks(self) -> None:
        def entries(page: Path) -> list[tuple[str, bool]]:
            # Only compare the primary sources. Notes can contain additional links.
            items = []
            _, body = self.content[page]
            for line in body.splitlines():
                if not line.startswith("- "):
                    continue
                title, _, byline = line[2:].partition(" _· ")
                source = re.search(r"\[\[[^]]+\]\((.+)\)\]_$", byline.rstrip())
                if not source:
                    self.fail(f"Missing source in {content_path(page)}: {line}")
                items.append((source.group(1), title.startswith("**") and title.endswith("**")))
            self.assertTrue(items, f"No reading list entries in {content_path(page)}")
            return items

        for section, metadata in self.series_sections.items():
            if not metadata.get("extra", {}).get("reading_list"):
                continue
            for page in self.members(section):
                with self.subTest(member=content_path(page)):
                    original = entries(page)
                    translation = page.with_suffix(".zh.md")
                    if translation in self.content:
                        self.assertEqual(entries(translation), original)

    def test_series_members_have_unique_weights_and_output_paths(self) -> None:
        all_output_paths: dict[str, Path] = {}

        for section in self.series_sections:
            weights: dict[int, Path] = {}
            for member in self.members(section):
                metadata = self.front_matter[member]
                label = content_path(member)
                weight = metadata.get("weight")
                output_path = metadata.get("path")

                with self.subTest(member=label):
                    self.assertIsInstance(weight, int, "Series members need an integer weight")
                    self.assertGreater(weight, 0, "Series member weights must be positive")
                    self.assertNotIn(
                        weight,
                        weights,
                        f"Duplicate weight also used by {content_path(weights[weight])}"
                        if weight in weights
                        else "Duplicate series weight",
                    )
                    if isinstance(weight, int):
                        weights[weight] = member

                    if output_path is None:
                        continue
                    self.assertIsInstance(output_path, str)
                    self.assertRegex(
                        output_path or "",
                        r"^blog/[^/].*[^/]$",
                        "Series output paths must use the form blog/post-slug",
                    )
                    self.assertNotIn(
                        output_path,
                        all_output_paths,
                        f"Duplicate output path also used by "
                        f"{content_path(all_output_paths[output_path])}"
                        if output_path in all_output_paths
                        else "Duplicate series output path",
                    )
                    all_output_paths[output_path] = member


if __name__ == "__main__":
    unittest.main()
