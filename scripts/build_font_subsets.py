"""Build versioned web-font subsets from the site's textual sources."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import signal
import sys
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from fontTools import subset
from fontTools import __version__ as fonttools_version
from fontTools.ttLib import TTFont


REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT_ROOTS = (
    REPO_ROOT / "content",
    REPO_ROOT / "data",
    REPO_ROOT / "templates",
    REPO_ROOT / "sass",
    REPO_ROOT / "static" / "js",
)
TEXT_FILES = (
    REPO_ROOT / "config.toml",
    REPO_ROOT / "static" / "search_index.zh.json",
)
TEXT_SUFFIXES = {".css", ".html", ".js", ".mjs", ".json", ".md", ".scss", ".toml", ".txt", ".xml"}
RENDERED_SUFFIXES = {".html", ".json", ".txt", ".xml"}
MANIFEST_PATH = REPO_ROOT / ".font-subsets-manifest.json"
LOCK_PATH = REPO_ROOT / ".font-subsets.lock"
SUBSET_FORMAT_VERSION = 4
FONT_ROOT = REPO_ROOT / "static/fonts"
GENERATED_ROOT = FONT_ROOT / "generated"
NOTO_SANS_SOURCE = FONT_ROOT / "noto-sans-sc/NotoSansSC-VariableFont_wght.woff2"
FONT_CSS = GENERATED_ROOT / "fonts.css"
FONT_CATALOG = GENERATED_ROOT / "manifest.json"
# These sources supply the language toggle, social links and press labels.
UI_SOURCES = {
    REPO_ROOT / "templates/base.html",
    REPO_ROOT / "templates/index.html",
    REPO_ROOT / "static/js/site-language.js",
    REPO_ROOT / "data/news.toml",
    REPO_ROOT / "data/papers.toml",
}


@dataclass(frozen=True)
class Coverage:
    site: set[int]
    ui: set[int]


@dataclass(frozen=True)
class FontTarget:
    label: str
    source: Path
    output: Path
    family: str
    weight: str
    style: str = "normal"
    cjk: bool = False
    ui_only: bool = False
    preload: bool = False


def latin_pair(
    family: str, stem: str, weight: str, upright: str, italic: str, *, preload: bool = False
) -> tuple[FontTarget, FontTarget]:
    """Share one family definition across the upright and on-demand italic faces."""
    return (
        FontTarget(family, FONT_ROOT / upright, GENERATED_ROOT / f"{stem}.woff2",
                   family, weight, preload=preload),
        FontTarget(family, FONT_ROOT / italic, GENERATED_ROOT / f"{stem}-italic.woff2",
                   family, weight, style="italic"),
    )


FONT_TARGETS = (
    FontTarget(
        "Noto Serif SC",
        FONT_ROOT / "noto-serif-sc/NotoSerifSC-VariableFont_wght.woff2",
        GENERATED_ROOT / "noto-serif.woff2",
        "Noto Serif SC Site", "200 900", cjk=True,
    ),
    FontTarget(
        "Noto Sans SC",
        NOTO_SANS_SOURCE,
        GENERATED_ROOT / "noto-sans.woff2",
        "Noto Sans SC Site", "100 900", cjk=True,
    ),
    FontTarget(
        "Noto Sans SC UI",
        NOTO_SANS_SOURCE,
        GENERATED_ROOT / "noto-sans-ui.woff2",
        "Noto Sans SC UI", "100 900", cjk=True, ui_only=True,
    ),
    *latin_pair(
        "Libre Baskerville", "display", "400 700",
        "libre-baskerville/LibreBaskerville-VariableFont_wght.woff2",
        "libre-baskerville/LibreBaskerville-Italic-VariableFont_wght.woff2",
        preload=True,
    ),
    *latin_pair(
        "Source Serif 4", "prose", "200 900",
        "source-serif-4/SourceSerif4Variable-Roman.ttf.woff2",
        "source-serif-4/SourceSerif4Variable-Italic.woff2",
    ),
    *latin_pair(
        "Source Sans 3", "sans", "200 900",
        "source-sans-3/SourceSans3VF-Upright.ttf.woff2",
        "source-sans-3/SourceSans3VF-Italic.ttf.woff2",
        preload=True,
    ),
)


# Scripts and punctuation covered by the site's Chinese fallback fonts. Keeping
# this independent of a fixed list of Han characters lets new posts expand the
# generated subset automatically.
CJK_RANGES = (
    (0x2E80, 0x33FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x20000, 0x2FA1F),
    (0x30000, 0x323AF),
)


def is_cjk_character(character: str) -> bool:
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in CJK_RANGES)


def textual_files(root: Path, suffixes: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in suffixes else []
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def characters_from_texts(sources: list[str]) -> set[int]:
    # Search input and runtime-formatted dates/numbers need printable ASCII.
    characters: set[int] = set(range(0x20, 0x7F))
    for source in sources:
        normalized = unicodedata.normalize("NFC", html.unescape(source))
        characters.update(ord(character) for character in normalized if character.isprintable())
    return characters


def characters_in(paths: list[Path]) -> set[int]:
    sources: list[str] = []
    for path in paths:
        try:
            sources.append(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            # A live-editing rename may happen between discovery and reading.
            continue
    return characters_from_texts(sources)


def source_characters() -> Coverage:
    paths = set(source_text_files())
    labels = characters_in(sorted(paths & UI_SOURCES))
    site = labels | characters_in(sorted(paths - UI_SOURCES))
    # Leave punctuation from translated templates in the main CJK faces.
    ui = {point for point in labels if is_cjk_character(chr(point)) and chr(point).isalpha()}
    return Coverage(site, ui)


def target_characters(target: FontTarget, required: Coverage) -> set[int]:
    """Partition one source snapshot without rereading files for every face."""
    if target.ui_only:
        return required.ui
    return {point for point in required.site if is_cjk_character(chr(point)) == target.cjk}


def unicode_range(codepoints: set[int]) -> str:
    ranges = []
    for point in sorted(codepoints):
        if ranges and ranges[-1][1] + 1 == point:
            ranges[-1][1] = point
        else:
            ranges.append([point, point])
    return ",".join(f"U+{start:X}" if start == end else f"U+{start:X}-{end:X}"
                    for start, end in ranges)


def source_text_files() -> list[Path]:
    paths: list[Path] = []
    for root in TEXT_ROOTS:
        paths.extend(textual_files(root, TEXT_SUFFIXES))
    paths.extend(path for path in TEXT_FILES if path.is_file())
    return sorted(set(paths))


def rendered_characters(root: Path) -> set[int]:
    return characters_in(textual_files(root, RENDERED_SUFFIXES))


def font_codepoints(path: Path) -> set[int]:
    with TTFont(path, lazy=True) as font:
        return set(font.getBestCmap() or {})


def describe_codepoints(codepoints: set[int], limit: int = 12) -> str:
    entries = [f"{chr(value)} (U+{value:04X})" for value in sorted(codepoints)[:limit]]
    if len(codepoints) > limit:
        entries.append(f"… and {len(codepoints) - limit} more")
    return ", ".join(entries)


def validate_source_fonts() -> None:
    for target in FONT_TARGETS:
        if not target.source.is_file():
            raise RuntimeError(f"Missing source font: {target.source.relative_to(REPO_ROOT)}")


def process_is_running(pid: int) -> bool:
    """Check a lock owner's liveness without signaling it on Windows."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            # Access denied still proves that a process owns the PID.
            return ctypes.get_last_error() == 5
        exit_code = ctypes.c_ulong()
        try:
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def generation_lock() -> object:
    """Serialize writers without adding a platform-specific dependency."""
    announced_wait = False
    while True:
        try:
            LOCK_PATH.mkdir()
            break
        except FileExistsError:
            try:
                owner = int((LOCK_PATH / "pid").read_text(encoding="ascii"))
            except FileNotFoundError:
                # mkdir and writing the owner PID are separate operations. Give
                # a newly-created lock time to finish initialization.
                if time.time() - LOCK_PATH.stat().st_mtime < 2:
                    time.sleep(0.1)
                    continue
                owner = 0
            except ValueError:
                owner = 0
            if owner and not process_is_running(owner):
                owner = 0
            if owner == 0:
                (LOCK_PATH / "pid").unlink(missing_ok=True)
                try:
                    LOCK_PATH.rmdir()
                except OSError:
                    time.sleep(0.1)
                continue
            if not announced_wait:
                print("Another font subset build is running; waiting…", flush=True)
                announced_wait = True
            time.sleep(0.25)
    try:
        (LOCK_PATH / "pid").write_text(str(os.getpid()), encoding="ascii")
        yield
    finally:
        (LOCK_PATH / "pid").unlink(missing_ok=True)
        try:
            LOCK_PATH.rmdir()
        except FileNotFoundError:
            pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def character_digest(required: set[int]) -> str:
    return hashlib.sha256(
        ",".join(f"{codepoint:X}" for codepoint in sorted(required)).encode("ascii")
    ).hexdigest()


def input_fingerprint(required: Coverage) -> dict[str, object]:
    validate_source_fonts()
    sources = {path: sha256(path) for path in {target.source for target in FONT_TARGETS}}
    return {
        "format_version": SUBSET_FORMAT_VERSION,
        "generator_sha256": sha256(Path(__file__)),
        "fonttools_version": fonttools_version,
        "faces": {
            target.output.name: [sources[target.source], character_digest(target_characters(target, required))]
            for target in FONT_TARGETS
        },
    }


def cache_key(required: Coverage) -> str:
    serialized = json.dumps(input_fingerprint(required), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_manifest() -> dict[str, object] | None:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return manifest if isinstance(manifest, dict) else None


def stale_targets(inputs: dict[str, object]) -> tuple[FontTarget, ...] | None:
    """None means a cache hit. An empty tuple only needs fresh CSS and manifests."""
    manifest = load_manifest() or {}
    previous = manifest.get("inputs")
    outputs = manifest.get("outputs")
    if not isinstance(previous, dict) or not isinstance(outputs, dict):
        return FONT_TARGETS
    faces = previous.get("faces")
    current = inputs["faces"]
    if not isinstance(faces, dict) or not isinstance(current, dict):
        return FONT_TARGETS
    if any(previous.get(k) != v for k, v in inputs.items() if k != "faces"):
        return FONT_TARGETS

    def intact(path: Path) -> bool:
        return path.is_file() and outputs.get(str(path.relative_to(REPO_ROOT))) == sha256(path)

    stale = tuple(
        target for target in FONT_TARGETS
        if faces.get(target.output.name) != current[target.output.name] or not intact(target.output)
    )
    if stale or previous != inputs or not intact(FONT_CSS) or not intact(FONT_CATALOG):
        return stale
    return None


def generated_paths() -> tuple[Path, ...]:
    return tuple(target.output for target in FONT_TARGETS) + (FONT_CSS, FONT_CATALOG)


def write_web_assets() -> None:
    """Emit the CSS and preload catalog from the same generated font files."""
    fonts = []
    faces = []
    for target in FONT_TARGETS:
        path = "/" + target.output.relative_to(REPO_ROOT / "static").as_posix()
        url = path + "?v=" + sha256(target.output)[:12]
        fonts.append({"url": url, "preload": target.preload})
        faces.append(
            f'@font-face{{font-family:"{target.family}";font-style:{target.style};'
            f'font-weight:{target.weight};font-display:swap;src:url("{url}") format("woff2");'
            f'unicode-range:{unicode_range(font_codepoints(target.output))}}}'
        )
    atomic_write(FONT_CSS, ("\n".join(faces) + "\n").encode())
    atomic_write(FONT_CATALOG, (json.dumps({"fonts": fonts}) + "\n").encode())


def write_manifest(inputs: dict[str, object]) -> None:
    manifest = {
        "inputs": inputs,
        "outputs": {
            str(output.relative_to(REPO_ROOT)): sha256(output)
            for output in generated_paths()
        },
    }
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    atomic_write(MANIFEST_PATH, rendered.encode("utf-8"))


def atomic_write(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_bytes(data)
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def subset_bytes(target: FontTarget, codepoints: set[int]) -> bytes:
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = ["*"]
    options.name_IDs = ["*"]
    options.name_languages = ["*"]
    options.notdef_outline = True
    options.recalc_timestamp = False
    options.recommended_glyphs = True

    font = subset.load_font(str(target.source), options)
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=codepoints)
    subsetter.subset(font)

    target.output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(suffix=".woff2", dir=target.output.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        subset.save_font(font, str(temporary), options)
        return temporary.read_bytes()
    finally:
        temporary.unlink(missing_ok=True)


def subset_job(job: tuple[FontTarget, set[int]]) -> tuple[FontTarget, bytes]:
    target, codepoints = job
    return target, subset_bytes(target, codepoints)


def ignore_interrupt_in_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def build_subsets(required: Coverage, targets: tuple[FontTarget, ...] = FONT_TARGETS) -> list[Path]:
    if not required.site:
        raise RuntimeError("No printable characters were found in the site sources")
    validate_source_fonts()
    jobs: list[tuple[FontTarget, set[int]]] = []
    for target in targets:
        supported = target_characters(target, required) & font_codepoints(target.source)
        if not supported:
            raise RuntimeError(f"{target.label} supports none of the characters used by the site")
        jobs.append((target, supported))

    if not jobs:
        return []
    changed: list[Path] = []
    pool = Pool(processes=min(4, len(jobs)), initializer=ignore_interrupt_in_worker)
    try:
        generated_fonts = pool.map(subset_job, jobs)
    except BaseException:
        # A failed job or interrupt must release the workers before the build lock.
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
    for target, generated in generated_fonts:
        current = target.output.read_bytes() if target.output.is_file() else None
        if current != generated:
            atomic_write(target.output, generated)
            changed.append(target.output)
    return changed


def ensure_subsets(required: Coverage) -> tuple[list[Path], bool]:
    if stale_targets(input_fingerprint(required)) is None:
        return [], True
    with generation_lock():
        # A concurrent process may have completed while this one waited.
        inputs = input_fingerprint(required)
        targets = stale_targets(inputs)
        if targets is None:
            return [], True
        print(f"Rebuilding {len(targets)} font subsets and refreshing metadata…", flush=True)
        changed = build_subsets(required, targets)
        write_web_assets()
        write_manifest(inputs)
        return changed, False


def validate_subsets(required: Coverage, *, context: str) -> None:
    for target in FONT_TARGETS:
        if not target.output.is_file():
            raise RuntimeError(
                f"Missing generated font: {target.output.relative_to(REPO_ROOT)}; run this script"
            )
        expected = target_characters(target, required) & font_codepoints(target.source)
        missing = expected - font_codepoints(target.output)
        if missing:
            raise RuntimeError(
                f"{target.output.relative_to(REPO_ROOT)} does not cover {context}: "
                f"{describe_codepoints(missing)}"
            )


def print_summary(required: Coverage, changed: list[Path], *, cached: bool = False) -> None:
    state = "already current" if cached else ("updated" if changed else "regenerated")
    sizes = ", ".join(
        f"{target.output.name} {target.output.stat().st_size / 1024:.0f} KiB"
        for target in FONT_TARGETS
    )
    print(f"Web-font subsets {state}: {len(required.site)} characters ({len(required.ui)} UI); {sizes}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify that generated subsets cover source text")
    parser.add_argument(
        "--check-rendered",
        type=Path,
        metavar="DIRECTORY",
        help="verify that generated subsets cover the rendered site",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even when the incremental manifest is current")
    parser.add_argument(
        "--print-cache-key",
        action="store_true",
        help="print a stable cache key for the current subset inputs",
    )
    args = parser.parse_args()

    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)
    try:
        required = source_characters()
        if args.print_cache_key:
            print(cache_key(required))
            return 0

        if args.check_rendered is not None:
            rendered_root = args.check_rendered.resolve()
            if not rendered_root.is_dir():
                raise RuntimeError(f"Rendered site directory does not exist: {rendered_root}")
            required = Coverage(required.site | rendered_characters(rendered_root), required.ui)

        if args.check:
            if stale_targets(input_fingerprint(required)) is not None:
                raise RuntimeError("Web-font subsets are stale; run this script without --check")
            validate_subsets(required, context="site sources")
            return 0

        if args.check_rendered is not None:
            validate_subsets(required, context="the rendered site")
            return 0

        if args.force:
            with generation_lock():
                print("Forcing web-font subset rebuild…", flush=True)
                changed = build_subsets(required)
                write_web_assets()
                write_manifest(input_fingerprint(required))
            cached = False
        else:
            changed, cached = ensure_subsets(required)
        print_summary(required, changed, cached=cached)
        return 0
    except KeyboardInterrupt:
        print("Font subset generation cancelled.", file=sys.stderr)
        return 130
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
