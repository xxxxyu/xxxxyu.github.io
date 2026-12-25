# Post series

Post series use a transparent Zola subsection so their members remain in the
main chronological Blog flow.

## Series section

Use `content/blog/<slug>-series/` for the series overview. Keep each post's
own URL independent of the series suffix. Add `_index.md` with:

```toml
+++
title = "Series title"
description = "Short description."
template = "series.html"
page_template = "blog-page.html"
sort_by = "weight"
transparent = true

[extra]
series = true
+++
```

The section title, description, URL, and ordered pages are the source of truth
for the overview and series metadata. Member posts use the same chronological
previous/next navigation as the rest of the Blog.

## Member posts

Place each member below the series directory. Give it a stable output path, a
weight with room for insertions, and a pointer to the series section:

```toml
path = "blog/existing-post-slug"
weight = 10

[extra]
series = "blog/<slug>-series/_index.md"
```

Use weights such as `10`, `20`, and `30`. The explicit `path` is required when
an existing post is moved into a series and its public URL must remain stable.
The `extra.series` pointer is also explicit because Zola omits transparent
sections from a rendered page's ancestor list.

Do not duplicate the series title in member front matter; templates derive it
from the referenced section. If a series later needs internal navigation or
progress text, add it through a series intro/outro rather than the site-wide
Blog navigation component.

After adding or reordering members, run:

```bash
uv run --locked python -m unittest discover -s tests -v
./build.sh
```

On Windows, use `.\build.ps1` for the final production-build check.

The repository tests validate the section convention, membership pointers,
weights, and stable output paths. Also check the series overview, Blog
navigation, Blog, Archive, Atom feed, search index, sitemap, and a narrow
viewport when the related templates or styles change.

## Reading recommendations

Use the series name, a two-digit issue number and the main topics in each
title, e.g. **阅读推荐 01｜科研、AI 与求职** and
**Reading List 01 · Research, AI & Jobs**. Use the preview description to
highlight a few particular reads by title or author. Use the issue number
for a stable slug, e.g. `reading-list-01`, so the topics can change without
changing the URL.

Set `reading_list = true` in the `[extra]` table of both series indexes.
All issues inherit the standard Blog template and the reading list styles.
Keep the same topics, source order and highlighted titles in both languages.

```markdown
- ML Job Interviews: The Ultimate Guide _· Silvia Sapora [[博客](https://silviasapora.github.io/blog/ml-interviews.html)]_
- **Time in the Chaos** _· Sharon Li [[个人网站](https://pages.cs.wisc.edu/~sharonli/time-in-the-chaos.html)]_
  - 很喜欢她分享的经历和观点，文笔也好，值得完整读一遍。
```

- Write one recommendation per line under a topic heading. Wrap only
  especially recommended titles in `**` to replace the bullet with ✦.
- Wrap the middle dot, author and source in underscores. Link only the
  source label, e.g. `[[博客](URL)]`, `[[公众号](URL)]` or `[[X](URL)]`.
- Add an indented bullet for an occasional one- or two-sentence note.
  The stylesheet adds a light vertical line. Skip routine keywords and summaries.

Localize the headings, source labels and notes. Keep original titles and
bylines where available in the page language. On the Chinese page, preserve
English titles. On the English page, use an author's own English title when
available. Give Chinese-only posts a short English title and identify the
language in the link, e.g. `[[WeChat, Chinese](URL)]`.

Add each new [translation pair](multilingual.md) under
`content/blog/reading-recommendations-series/`. Set `extra.series` to
`"blog/reading-recommendations-series/_index.md"` in both files. While drafting,
set `draft = true` only on the two new posts. Keep both series indexes
published. Remove the draft flag from both posts when the issue is ready.
