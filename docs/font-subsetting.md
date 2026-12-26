# Web-font subsetting and loading

`scripts/build_font_subsets.py` generates Noto Sans/Serif SC, Libre Baskerville,
Source Sans 3, and Source Serif 4 subsets from site-owned text. The original
variable fonts stay in their existing source directories, with their license
metadata intact. Zola excludes those build inputs from deployment. Only the
generated subsets and the small Site Symbols font are served.

## Automatic coverage and cache

The generator scans `content/`, `data/`, `templates/`, `sass/`, runtime JavaScript
(`.js` and `.mjs`), `config.toml`, and the Chinese search index. It normalizes
HTML entities and Unicode. The two site-wide CJK faces include the Chinese
characters in these sources. Latin faces include supported non-CJK characters
plus printable ASCII for search input, dates, and dynamic numbers. Characters
outside the generated coverage use the visitor's system fonts.

English pages also have a small Noto Sans SC subset for the language switch,
social links, and press labels. The generator extracts CJK letters from
`UI_SOURCES` (the base and home templates, language script, news and papers
data) during the same scan. English sans-serif text tries this face before
the site-wide Noto Sans SC subset. Other Chinese text can still load the
site-wide fonts. Chinese pages and pages switched to a Chinese interface
use the site-wide fonts directly. All pages share the same font URLs.

A browser that needs one character from a face downloads the entire subset
for that face. The generated CSS and preload catalog share the font definitions
in `FONT_TARGETS`. File writes use atomic replacement, and generated URLs always
use web path separators.

Generated fonts, CSS, and a preload catalog live in `static/fonts/generated/`.
This directory and `.font-subsets-manifest.json` are ignored by Git. The manifest
checks each face's source hash, character group and output hash. A new Han
character in a post rebuilds the two site-wide Chinese faces. A change to the
UI character set also rebuilds the small subset, even when the characters
already occur elsewhere. Replacing a source font rebuilds its subsets.
Changes to the generator or FontTools invalidate every face.
The watcher checks the source fonts' metadata between edits and the generator
checks their contents before reusing an output. The CSS declares each face's actual
Unicode range and gives its URL a content hash. Changes invalidate that font's
browser cache. Unchanged fonts retain their URL across pages and builds.

Only upright Libre Baskerville (headings) and Source Sans 3 (interface) are
preloaded. The browser requests Source Serif 4, italics and CJK fonts as
needed for rendered text. Font failures fall back to system text, so reading
does not depend on a JavaScript reveal step. CSS and page scripts use Zola's
`cachebust` URLs. HTTP caching handles font reuse. The site does not store video
or font blobs in localStorage.

## Entry points

- `scripts.prepare_assets` generates the Chinese search index before fonts.
- `serve.sh` / `serve.ps1` prepare assets before startup and use one source watcher.
- `build.sh` / `build.ps1` prepare assets, build Zola, and check rendered coverage.
- GitHub Actions caches the generated directory and incremental manifest.
- Tests check coverage, hashed URLs, incremental reuse, and deployment wiring.

The font generator retains its standalone generation and validation commands.
`scripts.prepare_assets --watch` watches for changes. After changing either
script, restart the development wrapper at the next normal startup so its watcher
uses the new code. Ordinary content edits are handled automatically.

```bash
uv run --locked python -m scripts.prepare_assets
uv run --locked python scripts/build_font_subsets.py --check
./build.sh
```
