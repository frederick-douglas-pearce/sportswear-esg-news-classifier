"""tooling/check-site-build.py reads each post off a built copy of the Pages site (#342, D071).

The built site here is a synthetic `_site` tree: a page per post at its permalink, with the
meta tags the site's `_includes/metadata.liquid` writes (`page.title` unescaped, as the site
writes it) and the post body's HTML passed through, as kramdown passes HTML blocks. The real production build runs in
`.github/workflows/site-build-check.yml`; these tests pin what the checker does with its
output, one finding class per test.
"""

from __future__ import annotations

import datetime as dt
import html
import importlib.util
import re
from pathlib import Path

import pytest

from tests.digest_v4_fixture import v4_pack
from tests.test_digest_sections import post as digest_body_source

_SCRIPT = Path(__file__).resolve().parents[1] / "tooling" / "check-site-build.py"
_spec = importlib.util.spec_from_file_location("check_site_build", _SCRIPT)
assert _spec is not None and _spec.loader is not None
csb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csb)

_CONFIG = "title: x\npermalink: /blog/:year/:title/\nmarkdown: kramdown\n"
_OG = "https://frederick-douglas-pearce.github.io/assets/img/test-post-og.png"
_TITLE = "A title & more"
_QUOTED_TITLE = 'A "quoted" title'


def _frontmatter(tags: str = '["esg", "launch"]', date: str = "2026-12-06 09:00:00-0800", title: str = _TITLE) -> str:
    escaped = title.replace("\\", "\\\\").replace('"', '\\"')
    return (
        "---\nlayout: post\n"
        f'title: "{escaped}"\n'
        f"date: {date}\n"
        'description: "d"\n'
        'categories: ["sportswear-sustainability-review"]\n'
        f"tags: {tags}\n"
        f"og_image: {_OG}\n"
        "og_card_source: posts/images/test-post/og-card.png\n"
        "---\n"
    )


def _digest_body() -> str:
    text = digest_body_source(v4_pack())
    return text.split("\n---\n", 1)[1]


def _page(title: str = _TITLE, og: str = _OG, body: str = "<p>Body.</p>") -> str:
    """A built page as the site writes one: meta tags (title unescaped, as
    `_includes/metadata.liquid` writes `{{ page.title }}`), then the rendered body."""
    return (
        "<html><head>"
        f'<meta property="og:title" content="{title} | Site">'
        f'<meta property="og:image" content="{og}">'
        f'<meta name="twitter:title" content="{title}">'
        "</head><body>"
        f'<h1 class="post-title">{html.escape(title)}</h1>'
        f"{body}</body></html>"
    )


class Site:
    """A post in this repo and the built site around it."""

    def __init__(self, tmp: Path, name: str = "2026-12-06-test-post.md") -> None:
        self.posts = tmp / "posts"
        self.posts.mkdir()
        self.site = tmp / "_site"
        (self.site / "assets" / "img").mkdir(parents=True)
        (self.site / "assets" / "img" / "test-post-og.png").write_bytes(b"png")
        self.config = tmp / "_config.yml"
        self.config.write_text(_CONFIG, encoding="utf-8")
        self.log = tmp / "build.log"
        self.log.write_text("Configuration file: _config.yml\n            Source: .\n", encoding="utf-8")
        self.post = self.posts / name

    def write(self, frontmatter: str, body: str, page: str | None, year: str = "2026", slug: str = "test-post") -> None:
        self.post.write_text(frontmatter + body, encoding="utf-8")
        if page is not None:
            out = self.site / "blog" / year / slug / "index.html"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(page, encoding="utf-8")

    def run(self, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
        code = csb.main([str(self.post), "--site", str(self.site), "--log", str(self.log), "--config", str(self.config)])
        out = capsys.readouterr()
        return code, out.out + out.err


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def _digest(site: Site, body: str | None = None, page_body: str | None = None) -> None:
    source = body if body is not None else _digest_body()
    site.write(_frontmatter(tags='["esg", "digest"]'), source, _page(body=page_body if page_body is not None else source))


class TestCleanPost:
    def test_a_post_built_as_written_passes(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        code, out = site.run(capsys)
        assert code == 0, out
        assert "ok   2026-12-06-test-post.md" in out

    def test_a_digest_built_as_written_passes(self, site: Site, capsys) -> None:
        _digest(site)
        code, out = site.run(capsys)
        assert code == 0, out

    def test_a_digest_whose_comment_markers_the_minifier_stripped_passes(self, site: Site, capsys) -> None:
        # jekyll-minifier may remove every HTML comment, the chart markers included.
        body = _digest_body()
        stripped = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
        assert stripped.count("<!--") == 0 and body.count("<!-- digest-chart:") > 0
        _digest(site, body=body, page_body=stripped)
        code, out = site.run(capsys)
        assert code == 0, out


class TestFindings:
    @pytest.mark.parametrize(
        "line",
        [
            "Build Warning: Layout 'nope' requested in _posts/2026-12-06-test-post.md does not exist.",
            "Error: YAML Exception reading /site/_posts/2026-12-06-test-post.md: (<unknown>): did not find expected key",
            "  Liquid EXCEPTION: Unknown tag 'x' in _posts/2026-12-06-test-post.md",
            "WARNING: something about _posts/2026-12-06-test-post.md",
        ],
    )
    def test_a_build_log_problem_naming_the_post(self, site: Site, capsys, line: str) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.log.write_text(line + "\n", encoding="utf-8")
        code, out = site.run(capsys)
        assert code == 1
        assert f"build log: {line.strip()}" in out

    def test_a_log_line_naming_the_post_without_a_problem_word_is_not_a_finding(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.log.write_text("Rendering: _posts/2026-12-06-test-post.md\n", encoding="utf-8")
        assert site.run(capsys)[0] == 0

    def test_a_warning_about_another_post_is_not_ours(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.log.write_text("Build Warning: Layout 'x' requested in _posts/2026-11-01-other.md does not exist.\n", encoding="utf-8")
        assert site.run(capsys)[0] == 0

    def test_a_missing_page(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", None)
        code, out = site.run(capsys)
        assert code == 1
        assert "no built page at blog/2026/test-post/index.html" in out

    def test_a_page_at_another_year_is_missing(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page(), year="2025")
        assert site.run(capsys)[0] == 1

    def test_a_different_title(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page(title="Another title"))
        code, out = site.run(capsys)
        assert code == 1
        assert "page title 'Another title'" in out

    def test_an_svg_title_is_not_read_as_the_page_title(self, site: Site, capsys) -> None:
        page = _page().replace('<meta name="twitter:title"', '<meta name="x"')
        page = page.replace("<body>", f"<body><svg><title>{html.escape(_TITLE)}</title></svg>")
        site.write(_frontmatter(), "Body.\n", page)
        assert site.run(capsys)[0] == 1

    def test_a_quoted_title_is_reported_with_its_cause(self, site: Site, capsys) -> None:
        # The site writes page.title unescaped, so the tag ends at the first `"`.
        site.write(_frontmatter(title=_QUOTED_TITLE), "Body.\n", _page(title=_QUOTED_TITLE))
        code, out = site.run(capsys)
        assert code == 1
        assert "page title 'A ' is not the post's title" in out
        assert "unescaped" in out

    def test_a_different_og_image(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page(og=_OG.replace("test-post", "other")))
        code, out = site.run(capsys)
        assert code == 1
        assert "og:image" in out

    def test_an_og_image_missing_from_the_built_assets(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        (site.site / "assets" / "img" / "test-post-og.png").unlink()
        code, out = site.run(capsys)
        assert code == 1
        assert "not in the built assets/img/" in out


class TestDigestMarkup:
    def test_a_figure_without_its_svg(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r"<svg\b.*?</svg>", "", body, count=1, flags=re.DOTALL)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "chart figures with no <svg>" in out

    def test_an_svg_moved_out_of_its_figure(self, site: Site, capsys) -> None:
        body = _digest_body()
        m = re.search(r'(<figure class="digest-figure" id="digest-chart-funnel">)(.*?)(<svg\b.*?</svg>)(.*?</figure>)', body, flags=re.DOTALL)
        assert m
        built = body[: m.start()] + m.group(1) + m.group(2) + m.group(4) + m.group(3) + body[m.end() :]
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "chart figures with no <svg>" in out

    def test_a_figure_lost_from_the_built_page(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r'<figure class="digest-figure" id="digest-chart-funnel">.*?</figure>', "", body, flags=re.DOTALL)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "chart figures differ" in out

    def test_the_last_chart_lost_from_the_built_page(self, site: Site, capsys) -> None:
        body = _digest_body()
        figures = list(re.finditer(r'<figure class="digest-figure".*?</figure>', body, flags=re.DOTALL))
        assert len(figures) > 1
        last = figures[-1]
        built = body[: last.start()] + body[last.end() :]
        _digest(site, body=body, page_body=built)
        assert site.run(capsys)[0] == 1

    def test_a_citation_token_lost(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = body.replace('<sup class="digest-ref">', "<sup>", 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "citation tokens" in out

    def test_a_citation_anchor_rewritten(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = body.replace('href="#digest-ref-', 'href="#ref-', 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "citation anchors" in out

    def test_a_brand_heading_lost(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r'<h3 id="digest-brand-[^"]+">', "<h3>", body, count=1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "brand headings differ" in out

    def test_a_sources_entry_lost(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r'<li id="digest-ref-[^"]+"', "<li", body, count=1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "Sources entries differ" in out

    def test_the_brand_row_lost(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = body.replace('<nav class="digest-brands"', '<nav class="x"', 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "brand rows" in out

    # Identity changes that keep every count: a checker comparing counts would pass them.
    def test_a_figure_id_changed(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = body.replace('id="digest-chart-funnel"', 'id="digest-chart-other"', 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "chart figures differ" in out

    def test_a_citation_anchor_repointed_to_another_key(self, site: Site, capsys) -> None:
        body = _digest_body()
        keys = sorted(set(re.findall(r'href="#digest-ref-([^"]+)"', body)))
        assert len(keys) >= 2
        built = body.replace(f'href="#digest-ref-{keys[0]}"', f'href="#digest-ref-{keys[1]}"', 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "citation anchors" in out

    def test_a_brand_heading_renamed(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r'<h3 id="digest-brand-([^"]+)">', r'<h3 id="digest-brand-\1-x">', body, count=1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "brand headings differ" in out

    def test_two_brand_headings_swapped(self, site: Site, capsys) -> None:
        body = _digest_body()
        ids = re.findall(r'<h3 id="(digest-brand-[^"]+)">', body)
        assert len(ids) >= 2
        built = body.replace(f'id="{ids[0]}"', "id=\"TMP\"", 1).replace(f'id="{ids[1]}"', f'id="{ids[0]}"', 1)
        built = built.replace('id="TMP"', f'id="{ids[1]}"', 1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "brand headings differ" in out

    def test_a_sources_entry_renamed(self, site: Site, capsys) -> None:
        body = _digest_body()
        built = re.sub(r'<li id="digest-ref-([^"]+)"', r'<li id="digest-ref-\1x"', body, count=1)
        _digest(site, body=body, page_body=built)
        code, out = site.run(capsys)
        assert code == 1
        assert "Sources entries differ" in out

    def test_footnote_markup_in_the_built_page(self, site: Site, capsys) -> None:
        body = _digest_body()
        _digest(site, body=body, page_body=body + '<div class="footnotes"><ol><li id="fn:1">x</li></ol></div>')
        code, out = site.run(capsys)
        assert code == 1
        assert "footnote markup" in out

    # kramdown writes a footnote as an inline `fnref:` marker plus an `fn:` entry inside
    # `div.footnotes`; each id arm is pinned on its own, with no `footnotes` class present.
    @pytest.mark.parametrize(
        "markup",
        [
            '<p>x<sup id="fnref:1" role="doc-noteref"><a href="#fn:1" rel="footnote">1</a></sup></p>',
            '<ol><li id="fn:1" role="doc-endnote"><p>A note.</p></li></ol>',
        ],
        ids=["fnref-marker", "fn-entry"],
    )
    def test_footnote_ids_without_the_footnotes_class(self, site: Site, capsys, markup: str) -> None:
        body = _digest_body()
        assert "footnotes" not in markup
        _digest(site, body=body, page_body=body + markup)
        code, out = site.run(capsys)
        assert code == 1
        assert "footnote markup" in out

    def test_a_digest_tag_with_no_chart_markup(self, site: Site, capsys) -> None:
        # The kind tag decides: a digest that lost its markup is reported, not skipped.
        _digest(site, body="Prose only.\n", page_body="<p>Prose only.</p>")
        code, out = site.run(capsys)
        assert code == 1
        assert "holds no chart figure" in out

    def test_a_launch_post_is_not_read_for_digest_markup(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Prose only.\n", _page())
        assert site.run(capsys)[0] == 0


class TestDatesAndInputs:
    def test_a_future_post_is_a_notice_not_a_finding(self, site: Site, capsys) -> None:
        site.write(_frontmatter(date="2999-01-02 09:00:00-0800"), "Body.\n", _page(), year="2999")
        code, out = site.run(capsys)
        assert code == 0, out
        assert "::notice::2026-12-06-test-post.md: dated 2999-01-02" in out
        assert "--future" in out

    def test_a_past_post_has_no_notice(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        assert "::notice::" not in site.run(capsys)[1]

    def test_the_permalink_year_is_the_utc_year(self, site: Site, capsys) -> None:
        # 20:00 on Dec 31 at -08:00 is Jan 1 in UTC, the build's clock.
        site.write(_frontmatter(date="2026-12-31 20:00:00-0800"), "Body.\n", _page(), year="2027")
        assert site.run(capsys)[0] == 0
        assert csb.post_datetime("2026-12-31 20:00:00-0800") == dt.datetime(2027, 1, 1, 4, tzinfo=dt.timezone.utc)
        assert csb.post_datetime("2026-06-01 01:00:00+0200").day == 31

    @pytest.mark.parametrize("permalink", ["/blog/:categories/:title/", "", "/:slug/"])
    def test_a_permalink_this_check_does_not_handle_is_an_input_error(self, site: Site, capsys, permalink: str) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.config.write_text(f"permalink: {permalink}\n", encoding="utf-8")
        code, out = site.run(capsys)
        assert code == 2
        assert "::error::check-site-build:" in out

    def test_a_missing_site_is_an_input_error(self, site: Site, capsys, tmp_path: Path) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.site = tmp_path / "nowhere"
        assert site.run(capsys)[0] == 2

    def test_a_missing_log_is_an_input_error(self, site: Site, capsys) -> None:
        site.write(_frontmatter(), "Body.\n", _page())
        site.log.unlink()
        assert site.run(capsys)[0] == 2

    @pytest.mark.parametrize("key", ["slug: other-slug", "permalink: /elsewhere/"])
    def test_a_post_level_slug_or_permalink_is_an_input_error(self, site: Site, capsys, key: str) -> None:
        site.write(_frontmatter().replace("layout: post\n", f"layout: post\n{key}\n"), "Body.\n", _page())
        code, out = site.run(capsys)
        assert code == 2
        assert f"a post-level {key.split(':')[0]} is not handled" in out

    def test_a_post_without_frontmatter_is_an_input_error(self, site: Site, capsys) -> None:
        site.write("", "Body.\n", _page())
        assert site.run(capsys)[0] == 2

    def test_the_title_is_read_with_its_escapes(self) -> None:
        fields = csb.frontmatter(_frontmatter(title=_QUOTED_TITLE))
        assert fields["title"] == _QUOTED_TITLE
        assert fields["tags"] == ["esg", "launch"]

    def test_the_committed_launch_post_reads(self) -> None:
        launch = Path(__file__).resolve().parents[1] / "posts" / "2026-12-06-sustainability-review-launch.md"
        fields = csb.frontmatter(launch.read_text(encoding="utf-8"))
        assert fields["title"].startswith("The Story Behind the Scorecard")
        assert "launch" in fields["tags"]
        assert str(fields["og_image"]).endswith("sustainability-review-launch-og.png")


_CAPTURE = Path(__file__).resolve().parent / "fixtures" / "site_build"
_CAPTURED_POST = _CAPTURE / "2026-12-12-zz-probe-342-digest.md"
_CAPTURED_PAGE = _CAPTURE / "2026-12-12-zz-probe-342-digest.production.html"


class TestProductionCapture:
    """A real production build of a digest post, not a stand-in (#342, D071).

    The pair was captured from the Site build check's run on a throwaway branch (draft PR
    #382, never merged): the post, generated from the v4 test fixture, and the page the
    site's production build (`JEKYLL_ENV=production`, jekyll-minifier) wrote for it. It
    pins what the stand-in pages above assume: the minifier strips every HTML comment, the
    chart markers included, and the elements the checker compares survive.
    """

    def _site(self, tmp_path: Path, page: str) -> Site:
        site = Site(tmp_path, name=_CAPTURED_POST.name)
        site.post.write_text(_CAPTURED_POST.read_text(encoding="utf-8"), encoding="utf-8")
        (site.site / "assets" / "img" / "zz-probe-342-digest-og.png").write_bytes(b"png")
        out = site.site / "blog" / "2026" / "zz-probe-342-digest" / "index.html"
        out.parent.mkdir(parents=True)
        out.write_text(page, encoding="utf-8")
        return site

    def test_the_production_page_has_no_comments_but_the_source_has_markers(self) -> None:
        page = _CAPTURED_PAGE.read_text(encoding="utf-8")
        assert "<!--" not in page
        assert _CAPTURED_POST.read_text(encoding="utf-8").count("<!-- digest-chart:") == 5

    def test_the_captured_production_page_passes(self, tmp_path: Path, capsys) -> None:
        site = self._site(tmp_path, _CAPTURED_PAGE.read_text(encoding="utf-8"))
        code, out = site.run(capsys)
        assert code == 0, out

    def test_a_figure_dropped_from_the_production_page_fails(self, tmp_path: Path, capsys) -> None:
        page = _CAPTURED_PAGE.read_text(encoding="utf-8")
        broken, n = re.subn(r'<figure class="digest-figure" id="digest-chart-funnel">.*?</figure>', "", page, flags=re.DOTALL)
        assert n == 1
        site = self._site(tmp_path, broken)
        code, out = site.run(capsys)
        assert code == 1
        assert "chart figures differ" in out
