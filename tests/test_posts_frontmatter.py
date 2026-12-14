#!/usr/bin/env python3
"""The frontmatter contract for ``posts/`` (the blog series sources).

``posts/README.md`` states the contract in prose; this module is what makes it a rule
rather than a suggestion. Everything asserted here is **structural** -- a field's
presence, a value's shape, one string equaling another. Nothing here judges whether a
post is any good, whether its prose reads human, or whether its claims are true. Those
are propositions about content, beyond what a structural guard can pin, so the two
that are checked by hand are attested by frontmatter fields instead (``humanizer_pass``,
``claims_verified``).

**Default-deny on the field set.** The check is an exact-set comparison, not a
"required fields are present" containment: an unrecognized key fails just as loudly as
a missing one. A contract that only checks for the fields it knows about silently
accepts a typo'd key name (``claims_verifed``) while the real field goes missing.

**The batteries at the bottom are the load-bearing part, and they are why a green run
means something while ``posts/`` and ``data/digest_packs/`` are empty.** The live tests
pass vacuously with nothing on disk -- a check that cannot fail. ``CheckerBatteryTests``
runs ``check_post`` against synthetic posts that are each wrong in one specific way, and
``DigestSeriesBatteryTests`` runs the series check against synthetic packs and posts; each
asserts the checker complains. Do not delete them to make a refactor easier; they are the
only evidence the checkers work at all.

Stdlib only, as in claude-code-loop, which this contract is ported from -- no
PyYAML. The frontmatter subset used here is flat ``key: value`` lines plus JSON-style inline lists, which is all the contract
permits.

**The digest series check is the one exception, and it imports inside its functions**
(#329, D055). ``_digest_series_problems`` checks the digest posts together against the packs
committed under ``data/digest_packs/``: each post's hashes name a committed pack, every
committed pack belongs to exactly one post, and the posts chain by date (the first says
``none``, each later one points back to the previous post's pack, and windows advance). It
verifies a pack by recomputing ``src.digest.pack.content_hash``, the builder's own definition
of the hash, so there is no second canonicalization here to drift from it. That definition
rounds floats and ``json.loads`` keeps the last of two duplicate keys, so a hash match alone
would pass an edit that adds digits past ``FLOAT_DIGITS`` or a duplicated key; both are refused
(the body must equal its canonical form, and duplicate keys fail to parse). Formatting and key
order are not checked, so a change to ``render_pack``'s layout cannot fail published packs. It does
not call ``src.digest.changes.check_pack``, whose schema-version gate is the drafting code's
concern and would fail published history if a later schema stops reading an old pack. The
``src.digest`` imports sit inside the functions that need them, so loading this module (three
other test modules load it by path) and ``check_post`` stay stdlib.

Run with:
    uv run pytest tests/test_posts_frontmatter.py
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import pathlib
import re
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_POSTS_DIR = _REPO_ROOT / "posts"

# Dated posts only. posts/README.md is the contract, not a post, and must not be scanned.
_POST_GLOB = "[0-9][0-9][0-9][0-9]-*.md"

_SERIES_CATEGORY = "sportswear-sustainability-review"

# Exact set. See the module docstring on why this is not a containment check.
_REQUIRED_FIELDS = frozenset({
    "layout",
    "title",
    "date",
    "description",
    "categories",
    "tags",
    "og_image",
    "og_card_source",
    "featured",
    "enable_math",
    "humanizer_pass",
    "claims_verified",
})

# The one accepted `enable_math` line (#344, D059). The Pages site loads MathJax, whose inline
# delimiter is `$...$`, unless `page.enable_math != false` fails (`_includes/scripts.liquid`),
# so two dollar figures in one paragraph would render as math. Checked on the raw line, not the
# parsed value: `_parse_frontmatter` strips quotes, and a quoted "false" is a non-empty string
# to Jekyll, which loads MathJax. No opt-in: a series post that needs math changes the contract.
_ENABLE_MATH_LINE = "enable_math: false"

# `enable_math: false` governs the post's own page only. The title is also shown on /blog/, the
# archive pages and other posts' related-posts lists, and the description on /blog/, where
# MathJax follows the site default; so neither field may hold a `$` at all (#344, D059).
_NO_DOLLAR_FIELDS = ("title", "description")

# The site's `_includes/metadata.liquid` writes `page.title` and `page.description` into meta
# tags' `content="..."` unescaped, so a `"` in either ends the attribute: the title's
# `twitter:title`/`og:title` and the description's `description`/`og:description` are
# truncated on the live page (#342, D071). Checked on the value as the parser reads it, after
# one pair of surrounding quotes is dropped, so an escaped `\"` is refused too.
_NO_QUOTE_FIELDS = ("title", "description")

# Required on a `digest` post only, and absent on a `launch` post (#312, D053): the digest's
# provenance (prompt version, model, the trend table's length in days, and the content_sha256
# of the issue's pack and of the previous issue's pack, or `none` for the first issue). With
# the committed packs they identify the inputs scripts/draft_digest.py drafted from. The prompt
# version must be in prompts/digest/registry.json and the model the one its config.json pins.
# Stripped on publish: they are also in DROP_FIELDS in tooling/publish-to-pages.py.
_DIGEST_FIELDS = frozenset({
    "digest_prompt_version",
    "digest_model",
    "digest_trend_days",
    "digest_pack_sha256",
    "digest_previous_pack_sha256",
})
_DIGEST_PROMPTS_DIR = _REPO_ROOT / "prompts" / "digest"
# Published packs (D052 §6); drafts/ beneath it is gitignored and never read (#329).
_PACKS_DIR = _REPO_ROOT / "data" / "digest_packs"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROMPT_VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+$")

# Exactly one of these must appear in `tags`. Closed set: see posts/README.md.
# `launch` is the one post that introduces the series; `digest` is each biweekly issue.
# DO NOT GROW THIS to make a post pass -- a kind vocabulary that admits every post
# sorts nothing. Topics (`trends`, `esg`, brand names) are ordinary tags.
_KIND_TAGS = frozenset({"launch", "digest"})

_FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-[a-z0-9]+(?:-[a-z0-9]+)*$")
# A time and a UTC offset, not a bare date.
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{4}$")
_ISO_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# The version-attestation grammar is defined once, in tooling/attestation.py, and
# loaded from there so this checker and tooling/check-humanizer-pass.py read the same
# definition.
_ATTESTATION_PATH = _REPO_ROOT / "tooling" / "attestation.py"
_spec = importlib.util.spec_from_file_location("attestation", _ATTESTATION_PATH)
assert _spec is not None and _spec.loader is not None, "cannot load %s" % _ATTESTATION_PATH
_attestation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_attestation)

# `none` records a step deliberately declined.
_DECLINED = _attestation.DECLINED


def _split_frontmatter(text):
    """Return the frontmatter body, or None if the file has no well-formed block.

    Returning None rather than raising keeps the *absence* of frontmatter a reportable
    problem like any other, instead of an error that reads as a broken test.
    """
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 3)
    if end == -1:
        return None
    return text[4:end + 1]


def _parse_frontmatter(body):
    """Flat ``key: value`` lines; JSON-style inline lists are decoded.

    Deliberately not a YAML parser. The contract permits no nesting, no block scalars
    and no anchors, so anything this cannot read is already outside the contract and
    surfaces as a missing or malformed field rather than being quietly accepted.
    """
    fields = {}
    for line in body.split("\n"):
        if not line.strip():
            continue
        key, sep, raw = line.partition(":")
        if not sep or key != key.strip() or not key:
            fields.setdefault("__malformed__", []).append(line)
            continue
        value = raw.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                value = json.loads(value)
            except ValueError:
                fields.setdefault("__malformed__", []).append(line)
                continue
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[key] = value
    return fields


def _digest_version_problems(fields, prompts_dir=None):
    """The prompt version must be registered, and the model the one its config.json pins."""
    prompts_dir = prompts_dir or _DIGEST_PROMPTS_DIR
    if "digest_prompt_version" not in fields:
        return []
    version = str(fields["digest_prompt_version"])
    if not _PROMPT_VERSION_RE.match(version):
        return ["digest_prompt_version must be a vX.Y.Z digest prompt version, got %r" % version]
    registry = json.loads((prompts_dir / "registry.json").read_text(encoding="utf-8"))
    if version not in registry.get("versions", {}):
        return [
            "digest_prompt_version %r is not in prompts/digest/registry.json (%s)"
            % (version, ", ".join(sorted(registry.get("versions", {}))))
        ]
    if "digest_model" not in fields:
        return []
    config = json.loads((prompts_dir / version / "config.json").read_text(encoding="utf-8"))
    pinned = config.get("model_config", {}).get("model")
    if str(fields["digest_model"]) != pinned:
        return [
            "digest_model %r is not the model digest prompt %s pins (%r)"
            % (fields["digest_model"], version, pinned)
        ]
    return []


def check_post(filename, text):
    """Return a list of contract violations. Empty list means the post conforms.

    ``filename`` is the stem (no ``.md``), because the date-matching rule couples the
    two and a checker that only sees the body cannot enforce it.
    """
    problems = []

    if not _FILENAME_RE.match(filename):
        problems.append(
            "filename %r is not YYYY-MM-DD-lowercase-slug" % filename
        )

    body = _split_frontmatter(text)
    if body is None:
        return problems + ["no well-formed --- frontmatter block"]

    fields = _parse_frontmatter(body)
    for bad in fields.pop("__malformed__", []):
        problems.append("unparseable frontmatter line: %r" % bad)

    present = frozenset(fields)
    is_digest = isinstance(fields.get("tags"), list) and "digest" in fields["tags"]
    expected = _REQUIRED_FIELDS | _DIGEST_FIELDS if is_digest else _REQUIRED_FIELDS
    for missing in sorted(expected - present):
        problems.append("missing field: %s" % missing)
    for extra in sorted(present - expected):
        problems.append(
            "unrecognized field: %s -- the field set is closed; a typo'd key "
            "reads as one of these" % extra
        )

    # Every field non-empty. `featured: false` is a legitimate falsey value, so test
    # emptiness by string content rather than truthiness -- the bug this avoids is a
    # post whose `featured: false` is reported as a missing value.
    for key, value in sorted(fields.items()):
        if isinstance(value, list):
            if not value:
                problems.append("empty list: %s" % key)
        elif not str(value).strip():
            problems.append("empty field: %s" % key)

    if "layout" in fields and fields["layout"] != "post":
        problems.append("layout must be 'post', got %r" % (fields["layout"],))

    if "categories" in fields and fields["categories"] != [_SERIES_CATEGORY]:
        problems.append(
            "categories must be exactly [%r] -- it names the SERIES and drives the "
            "site's filter chips, not the post's subject; got %r"
            % (_SERIES_CATEGORY, fields["categories"])
        )

    if "date" in fields:
        date = str(fields["date"])
        if not _DATE_RE.match(date):
            problems.append(
                "date must be 'YYYY-MM-DD HH:MM:SS+ZZZZ' (a time and an offset, not a "
                "bare date), got %r" % date
            )
        elif _FILENAME_RE.match(filename):
            stem_day = _FILENAME_RE.match(filename).group(1)
            if not date.startswith(stem_day):
                problems.append(
                    "date %r does not match the filename's %s" % (date, stem_day)
                )

    if "featured" in fields and fields["featured"] not in ("true", "false"):
        problems.append("featured must be true or false, got %r" % (fields["featured"],))

    # Every top-level `enable_math` line, not the parsed value: the parser keeps the last of
    # duplicate keys, as Jekyll does, so one good line must not cover for a later bad one.
    math_lines = [
        line for line in body.split("\n") if line.partition(":")[0] == "enable_math"
    ]
    if math_lines and math_lines != [_ENABLE_MATH_LINE]:
        problems.append(
            "enable_math must be one unquoted line %r (MathJax reads `$...$` as math), got %r"
            % (_ENABLE_MATH_LINE, math_lines)
        )
    for key in _NO_DOLLAR_FIELDS:
        if key in fields and "$" in str(fields[key]):
            problems.append(
                "%s must not contain `$`: it is shown on site pages where MathJax reads "
                "`$...$` as math (write USD), got %r" % (key, fields[key])
            )
    for key in _NO_QUOTE_FIELDS:
        if key in fields and '"' in str(fields[key]):
            problems.append(
                "%s must not contain `\"`: the site writes it into meta tags unescaped, "
                "so it would cut them short (use curly quotes or none), got %r" % (key, fields[key])
            )

    if "tags" in fields and isinstance(fields["tags"], list):
        kinds = sorted(set(fields["tags"]) & _KIND_TAGS)
        if len(kinds) != 1:
            problems.append(
                "tags must carry exactly one kind tag from %s, found %s"
                % (sorted(_KIND_TAGS), kinds or "none")
            )
    elif "tags" in fields:
        problems.append("tags must be an inline list, got %r" % (fields["tags"],))

    if "og_image" in fields and not str(fields["og_image"]).startswith("https://"):
        problems.append("og_image must be an absolute https URL, got %r" % (fields["og_image"],))

    if "og_card_source" in fields:
        src = str(fields["og_card_source"])
        # `tooling/check-og-cards.py` also reads this field, in the
        # `og-card-guard` workflow. No claim is made here about how the two
        # relate: two drafts of such a claim were written and both were false.
        if src.startswith("/") or ".." in pathlib.PurePosixPath(src).parts:
            problems.append(
                "og_card_source must be a repo-relative path that does not escape the "
                "repo, got %r" % src
            )

    if is_digest:
        problems.extend(_digest_version_problems(fields))
        if "digest_trend_days" in fields and not re.match(r"^[1-9]\d*$", str(fields["digest_trend_days"])):
            problems.append(
                "digest_trend_days must be a positive whole number of days, got %r"
                % (fields["digest_trend_days"],)
            )
        if "digest_pack_sha256" in fields and not _SHA256_RE.match(str(fields["digest_pack_sha256"])):
            problems.append(
                "digest_pack_sha256 must be the pack's 64-hex content_sha256, got %r"
                % (fields["digest_pack_sha256"],)
            )
        if "digest_previous_pack_sha256" in fields:
            value = str(fields["digest_previous_pack_sha256"])
            if value != _DECLINED and not _SHA256_RE.match(value):
                problems.append(
                    "digest_previous_pack_sha256 must be the previous pack's 64-hex "
                    "content_sha256, or %r for the first issue, got %r" % (_DECLINED, value)
                )

    if "humanizer_pass" in fields:
        value = str(fields["humanizer_pass"])
        if not _attestation.is_version_attestation(value):
            problems.append(
                "%s must be a vX.Y.Z version or %r, got %r"
                % ("humanizer_pass", _DECLINED, value)
            )

    if "claims_verified" in fields:
        value = str(fields["claims_verified"])
        if value != _DECLINED and not _ISO_DAY_RE.match(value):
            problems.append(
                "claims_verified must be the YYYY-MM-DD the post's receipts were "
                "walked, or %r, got %r" % (_DECLINED, value)
            )

    return problems


def _pack_window(pack):
    """The pack's window as ``(start, end)`` dates and ``None``, or ``None`` and the reason.

    Dates must be strict ``YYYY-MM-DD``: ``date.fromisoformat`` alone also takes ``20261204``
    (Python 3.11+). The filename check would then accept ``20261204.json``, which is not D052 §6's
    ``<end-date>.json``, and ``check_predecessor``'s string comparison would misorder it against
    dashed dates.
    """
    window = pack.get("window")
    if not isinstance(window, dict):
        return None, "has no window object"
    days = []
    for key in ("start", "end"):
        value = window.get(key)
        if not isinstance(value, str) or not _ISO_DAY_RE.match(value):
            return None, "window.%s must be a YYYY-MM-DD date, got %r" % (key, value)
        try:
            days.append(datetime.date.fromisoformat(value))
        except ValueError:
            return None, "window.%s %r is not a calendar date" % (key, value)
    if days[0] > days[1]:
        return None, "window starts %s, after it ends %s" % (days[0], days[1])
    return (days[0], days[1]), None


def _committed_pack_problems(packs_dir):
    """Check every committed pack. Returns ``(problems, verified, failed)``.

    A committed pack is a ``*.json`` file directly in ``packs_dir`` (``drafts/`` is never
    read). It must parse as a JSON object, its ``content_sha256`` must equal the hash
    recomputed from its body, its window must be valid, and its filename must be
    ``<window.end>.json`` (D052 §6). It must be a regular file, not a symlink (which could point
    into ``drafts/``) or a directory. Its values are checked, not its bytes: no duplicate keys,
    and the body must equal its canonical (float-rounded) form, so every value read is a value
    hashed. ``verified`` maps each passing pack's hash to its file and window; ``failed`` maps
    the hash a failing pack records (when it parsed as an object and records a string hash) to
    its file, so a post naming it is told which file failed rather than that none exists. Two
    files cannot share a body: the body's ``window.end`` is the filename.
    """
    from src.digest.pack import canonical_json, content_hash

    def refuse_duplicate_keys(pairs):
        seen = {}
        for key, value in pairs:
            if key in seen:
                raise ValueError("duplicate key %r" % key)
            seen[key] = value
        return seen

    problems, verified, failed = [], {}, {}
    packs_dir = pathlib.Path(packs_dir)
    paths = sorted(packs_dir.glob("*.json")) if packs_dir.is_dir() else []
    for path in paths:
        # Reported, not filtered: a symlink can point into drafts/, and a dangling one or a
        # directory named like a pack is a committed entry that is not a pack.
        if path.is_symlink():
            problems.append("pack %s is a symlink; a committed pack is a regular file" % path.name)
            continue
        if not path.is_file():
            problems.append("pack %s is not a regular file" % path.name)
            continue
        try:
            pack = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=refuse_duplicate_keys)
        except (OSError, ValueError) as e:
            problems.append("pack %s does not parse as JSON: %s" % (path.name, e))
            continue
        if not isinstance(pack, dict):
            problems.append("pack %s is not a JSON object" % path.name)
            continue
        recorded = pack.get("content_sha256")
        reasons = []
        body = {k: v for k, v in pack.items() if k != "content_sha256"}
        # Every value read must be a value hashed: content_hash rounds floats, so a body with
        # digits past FLOAT_DIGITS would hash the same as the rounded one. (A NaN also fails
        # this, since NaN != NaN; the builder writes null, never NaN.)
        if json.loads(canonical_json(body)) != body:
            reasons.append("its values are not in canonical form (a float carries digits past "
                           "FLOAT_DIGITS); the file was changed after it was built")
        actual = content_hash(pack)
        if recorded != actual:
            reasons.append(
                "content_sha256 %r does not match its body (%s); the file was changed after it "
                "was built" % (recorded, actual)
            )
        window, why = _pack_window(pack)
        if why:
            reasons.append(why)
        elif path.stem != pack["window"]["end"]:
            reasons.append("filename must be <window.end>.json (%s.json)" % pack["window"]["end"])
        if reasons:
            problems.extend("pack %s: %s" % (path.name, r) for r in reasons)
            if isinstance(recorded, str):
                failed[recorded] = path.name
            continue
        verified[recorded] = {"file": path.name, "start": window[0], "end": window[1]}
    return problems, verified, failed


def _digest_series_problems(posts, packs_dir):
    """Return the digest series' violations over ``posts`` (``(stem, text)`` pairs) and packs.

    Only posts tagged ``digest`` take part; ``check_post`` reports each post's own fields, and a
    missing or malformed hash here simply matches no pack. The chain (D055, the ruling on #329):
    digest posts ordered by ``date`` with its UTC offset; the first says ``none``; each later
    post's ``digest_previous_pack_sha256`` is the previous post's ``digest_pack_sha256``; along
    the chain the previous pack's window ends before the current one starts (a gap is allowed);
    every committed pack is the ``digest_pack_sha256`` of exactly one digest post.
    """
    problems, verified, failed = _committed_pack_problems(packs_dir)

    digests = []
    for stem, text in posts:
        body = _split_frontmatter(text)
        if body is None:
            continue
        fields = _parse_frontmatter(body)
        if isinstance(fields.get("tags"), list) and "digest" in fields["tags"]:
            digests.append((stem, fields))

    def unmatched(stem, field, value):
        if value in failed:
            return "post %s: %s %s names pack %s, which failed verification" % (
                stem, field, value, failed[value])
        return "post %s: %s %s matches no committed pack under data/digest_packs/" % (
            stem, field, value)

    claims = {}
    for stem, fields in digests:
        pack_hash = str(fields.get("digest_pack_sha256", ""))
        if pack_hash in verified:
            claims.setdefault(pack_hash, []).append(stem)
        else:
            problems.append(unmatched(stem, "digest_pack_sha256", pack_hash))
        previous = str(fields.get("digest_previous_pack_sha256", ""))
        if previous != _DECLINED and previous not in verified:
            problems.append(unmatched(stem, "digest_previous_pack_sha256", previous))

    for pack_hash, info in sorted(verified.items(), key=lambda kv: kv[1]["file"]):
        stems = claims.get(pack_hash, [])
        if not stems:
            problems.append(
                "pack %s is not the digest_pack_sha256 of any digest post; a pack is published "
                "with its post" % info["file"]
            )
        elif len(stems) > 1:
            problems.append(
                "pack %s is the digest_pack_sha256 of more than one digest post: %s"
                % (info["file"], ", ".join(sorted(stems)))
            )

    placed, unplaceable = [], False
    for stem, fields in digests:
        try:
            instant = datetime.datetime.strptime(str(fields.get("date", "")), "%Y-%m-%d %H:%M:%S%z")
        except ValueError:
            problems.append(
                "cannot place post %s in the series: date %r is not 'YYYY-MM-DD HH:MM:SS+ZZZZ'"
                % (stem, fields.get("date"))
            )
            unplaceable = True
            continue
        placed.append((instant, stem, fields))
    placed.sort(key=lambda p: (p[0], p[1]))
    for (a_instant, a_stem, _), (b_instant, b_stem, _) in zip(placed, placed[1:]):
        if a_instant == b_instant:
            problems.append(
                "posts %s and %s are dated the same instant; the series cannot order them"
                % (a_stem, b_stem)
            )
            unplaceable = True
    if unplaceable:
        # The order-dependent checks below would name the wrong neighbors. The pack, per-post
        # hash and orphan checks above still ran, and the run already fails.
        problems.append("series chain not checked: every digest post needs a distinct, parseable date")
        return problems

    for i, (_, stem, fields) in enumerate(placed):
        previous = str(fields.get("digest_previous_pack_sha256", ""))
        if i == 0:
            if previous != _DECLINED:
                problems.append(
                    "post %s is the first digest post, so its digest_previous_pack_sha256 must be "
                    "%s, got %s" % (stem, _DECLINED, previous)
                )
            continue
        _, before_stem, before = placed[i - 1]
        expected = str(before.get("digest_pack_sha256", ""))
        if previous == _DECLINED:
            problems.append(
                "post %s says digest_previous_pack_sha256: %s, but it follows %s; it should point "
                "back to that post's pack %s" % (stem, _DECLINED, before_stem, expected)
            )
        elif previous != expected:
            older = [s for _, s, f in placed[:i - 1] if str(f.get("digest_pack_sha256", "")) == previous]
            if older:
                problems.append(
                    "post %s points back to an older pack (%s's), not the previous post %s's pack %s"
                    % (stem, older[0], before_stem, expected)
                )
            else:
                problems.append(
                    "post %s: digest_previous_pack_sha256 %s is not the digest_pack_sha256 %s of "
                    "the previous post %s" % (stem, previous, expected, before_stem)
                )
        # The same rule as src.digest.changes.check_predecessor, which is not called because it
        # runs check_pack's schema gate. A pair with an unverified pack is skipped: every
        # unverified pack is already a problem above, and so is every post naming one, so the
        # run fails anyway. Relaxing _committed_pack_problems would open this check.
        current_pack = verified.get(str(fields.get("digest_pack_sha256", "")))
        before_pack = verified.get(expected)
        if current_pack and before_pack and not before_pack["end"] < current_pack["start"]:
            problems.append(
                "windows do not advance from post %s to post %s: %s ends %s, not before %s starts %s"
                % (before_stem, stem, before_pack["file"], before_pack["end"],
                   current_pack["file"], current_pack["start"])
            )
    return problems


def _digest_chart_problems(posts, packs_dir):
    """Return each digest post's chart findings against its committed pack (#359, D064).

    A post whose ``digest_pack_sha256`` names a verified committed pack is checked with
    ``src.digest.charts.check_charts`` in post mode, the trend table its ``digest_trend_days``
    names: on a schema 1.1 pack it must hold exactly the expected charts (the funnel, the weekly
    totals, one per window brand), each byte-equal to what the pack generates, so a chart edited
    after ``digest_issue.py check`` cannot merge. A post naming no verified pack is left to
    ``_digest_series_problems``, which reports it. Imports inside the function, as the series
    check does.
    """
    from src.digest.changes import DigestInputError
    from src.digest.charts import check_charts

    _, verified, _ = _committed_pack_problems(packs_dir)
    problems = []
    for stem, text in posts:
        body = _split_frontmatter(text)
        if body is None:
            continue
        fields = _parse_frontmatter(body)
        if not (isinstance(fields.get("tags"), list) and "digest" in fields["tags"]):
            continue
        info = verified.get(str(fields.get("digest_pack_sha256", "")))
        if info is None:
            continue
        pack = json.loads(pathlib.Path(packs_dir).joinpath(info["file"]).read_text(encoding="utf-8"))
        days = str(fields.get("digest_trend_days", ""))
        try:
            findings = check_charts(
                text.replace("\r\n", "\n"), pack, int(days) if days.isdigit() else None, post=True,
                view4=_digest_view(fields) == 4,
            )
        except (DigestInputError, KeyError, TypeError, ValueError, AttributeError) as e:
            findings = ["charts not checked: %s" % e]
        problems.extend("post %s: %s" % (stem, f) for f in findings)
    return problems


def _digest_prompt(fields):
    """The digest prompt a digest post's ``digest_prompt_version`` names, or None when the version
    does not load (the frontmatter contract reports an unregistered version)."""
    from src.digest.changes import DigestInputError
    from src.digest.draft import load_prompt

    try:
        return load_prompt(str(fields.get("digest_prompt_version", "")))
    except (DigestInputError, KeyError, TypeError, ValueError, OSError):
        return None


def _digest_view(fields):
    """The prompt view a digest post's ``digest_prompt_version`` reads, or None (``_digest_prompt``)."""
    prompt = _digest_prompt(fields)
    return None if prompt is None else prompt.view


def _digest_check_problems(posts, packs_dir):
    """Return each digest post's claim-check findings against its committed pack (#361, D067).

    Runs ``src.digest.postcheck.check_text`` in post mode, the order ``digest_issue.py check``
    runs, and reports its citation (``REFS``) findings and the claim check's: links not in the
    pack, quote findings (nested quotes and dropped quotation marks included), article text copied
    without quotation marks (``COPY``, #370, D070), unparsed text, Jekyll syntax and, on a view-4
    post, the brand sections (structure, tag lines, uncited text after a paragraph's last
    citation, citations of articles not labeled for the section's brand, inline links, fake
    citations, backticks) and the code-written tail from ``## Sources`` on, methods footer
    included (``LAYOUT``, #335, D068). Chart findings and render placeholders have their own tests below. A
    post whose version does not load is left to the frontmatter contract, and a post naming no
    verified pack to ``_digest_series_problems``. A post that cannot be checked (no usable
    ``digest_trend_days`` on view 4, a pack the check refuses) is reported, not passed.
    """
    from src.digest.changes import DigestInputError
    from src.digest.claims import FINDING_STATUSES, copy_label
    from src.digest.postcheck import check_text

    _, verified, _ = _committed_pack_problems(packs_dir)
    problems = []
    for stem, text in posts:
        body = _split_frontmatter(text)
        if body is None:
            continue
        fields = _parse_frontmatter(body)
        if not (isinstance(fields.get("tags"), list) and "digest" in fields["tags"]):
            continue
        prompt = _digest_prompt(fields)
        view = None if prompt is None else prompt.view
        info = verified.get(str(fields.get("digest_pack_sha256", "")))
        if view is None or info is None:
            continue
        pack = json.loads(pathlib.Path(packs_dir).joinpath(info["file"]).read_text(encoding="utf-8"))
        days = str(fields.get("digest_trend_days", ""))
        if view == 4 and not days.isdigit():
            problems.append("post %s: not checked: digest_trend_days %r is not a number of days" % (stem, days))
            continue
        try:
            checked = check_text(text, pack, int(days) if days.isdigit() else None, prompt=prompt, post=True)
        except (DigestInputError, KeyError, TypeError, ValueError, AttributeError) as e:
            problems.append("post %s: not checked: %s" % (stem, e))
            continue
        result = checked.result
        found = ["REFS %s" % f for f in checked.refs]
        found += ["LINK not in the pack: %s" % u for u in result.unknown_links]
        # One line per reason, so a quote failing two ways shows both (#370)
        found += [
            "QUOTE (para %d) %s: %s" % (q.paragraph, reason, q.text)
            for q in result.findings
            for reason in (
                ([q.status] if q.status in FINDING_STATUSES else [])
                + (["nested"] if q.nested else [])
                + (["drops quotation marks"] if q.dropped_marks else [])
            )
        ]
        found += [copy_label(c) for c in result.copies]
        found += ["UNPARSED (para %d) %s: %s" % (u.paragraph, u.reason, u.text) for u in result.unparsed]
        found += ["SYNTAX (line %d) %s %s" % (j.line, j.construct, j.token) for j in result.jekyll_syntax]
        found += ["SECTION %s" % f for f in result.sections]
        found += ["LAYOUT %s" % f for f in checked.layout]
        problems.extend("post %s: %s" % (stem, f) for f in found)
    return problems


def _placeholder_problems(posts):
    """Return each post's render-step comments still in it (#360, D065): the working headline
    and the owner-note scaffold that ``digest_issue.py render`` writes into a working copy. Both
    are deleted at PR time; left in, they publish in the page source. ``src.digest.refs`` is
    stdlib-only; imported inside the function, as the series check imports."""
    from src.digest.refs import placeholders

    problems = []
    for stem, text in posts:
        problems.extend("post %s: %s" % (stem, f) for f in placeholders(text.replace("\r\n", "\n")))
    return problems


def _live_posts():
    if not _POSTS_DIR.is_dir():
        return []
    return sorted(_POSTS_DIR.glob(_POST_GLOB))


class LivePostTests(unittest.TestCase):
    """Every dated post on disk conforms.

    These pass vacuously while posts/ is empty. That is not a hole -- it is why
    CheckerBatteryTests below exists.
    """

    def test_every_post_conforms_to_the_frontmatter_contract(self) -> None:
        for path in _live_posts():
            with self.subTest(post=path.name):
                problems = check_post(path.stem, path.read_text(encoding="utf-8"))
                self.assertEqual(
                    problems,
                    [],
                    "%s violates posts/README.md's frontmatter contract:\n  - %s"
                    % (path.name, "\n  - ".join(problems)),
                )

    def test_readme_is_not_scanned_as_a_post(self) -> None:
        # The contract doc lives in the same directory and would fail every check.
        # Pinned because widening _POST_GLOB is an easy, silent way to break this.
        self.assertNotIn("README.md", [p.name for p in _live_posts()])


class LiveSeriesTests(unittest.TestCase):
    """The digest posts on disk chain through the packs committed under data/digest_packs/.

    Vacuous while both are empty; DigestSeriesBatteryTests below is the evidence the check works.
    """

    def test_digest_series_chains_through_committed_packs(self) -> None:
        posts = [(p.stem, p.read_text(encoding="utf-8")) for p in _live_posts()]
        problems = _digest_series_problems(posts, _PACKS_DIR)
        self.assertEqual(
            problems,
            [],
            "the digest series violates the chain rule (D055):\n  - %s" % "\n  - ".join(problems),
        )

    def test_no_post_keeps_a_render_placeholder(self) -> None:
        posts = [(p.stem, p.read_text(encoding="utf-8")) for p in _live_posts()]
        problems = _placeholder_problems(posts)
        self.assertEqual(
            problems,
            [],
            "a post still carries a render-step comment; write the title and the owner's note, "
            "then delete the comment:\n  - %s" % "\n  - ".join(problems),
        )

    def test_digest_posts_pass_the_claim_check(self) -> None:
        posts = [(p.stem, p.read_text(encoding="utf-8")) for p in _live_posts()]
        problems = _digest_check_problems(posts, _PACKS_DIR)
        self.assertEqual(
            problems,
            [],
            "a digest post fails the claim check against its committed pack (D056, D065, D067); "
            "run scripts/digest_issue.py check (and refs --write for REFS):\n  - %s" % "\n  - ".join(problems),
        )

    def test_digest_charts_equal_what_their_packs_generate(self) -> None:
        posts = [(p.stem, p.read_text(encoding="utf-8")) for p in _live_posts()]
        problems = _digest_chart_problems(posts, _PACKS_DIR)
        self.assertEqual(
            problems,
            [],
            "a digest post's charts differ from its committed pack (D064); run "
            "scripts/digest_issue.py charts --write:\n  - %s" % "\n  - ".join(problems),
        )


_GOOD = """---
layout: post
title: "Introducing the Sportswear Sustainability Review"
date: 2026-12-15 09:00:00-0800
description: "A biweekly look at what the news says about sportswear brands' ESG record."
categories: ["sportswear-sustainability-review"]
tags: ["esg", "sustainability", "launch"]
og_image: https://frederick-douglas-pearce.github.io/assets/img/sustainability-review-launch-og.png
og_card_source: posts/images/sustainability-review-launch/og-card.png
featured: false
enable_math: false
humanizer_pass: v3.0.0
claims_verified: 2026-12-15
---

Body.
"""

_GOOD_STEM = "2026-12-15-sustainability-review-launch"

_GOOD_DIGEST = _GOOD.replace('"launch"]', '"digest"]', 1).replace(
    "featured: false\n",
    "featured: false\n"
    "digest_prompt_version: v0.1.0\n"
    "digest_model: claude-sonnet-5-5\n"
    "digest_trend_days: 90\n"
    "digest_pack_sha256: " + "a" * 64 + "\n"
    "digest_previous_pack_sha256: " + "b" * 64 + "\n",
    1,
)


class _ComplaintAssertions:
    """The needle discipline, shared by the post battery and the series battery."""

    def _assert_complains(self, problems, *needles):
        """The complaint must name the thing that was broken.

        Asserting only that *some* problem was reported is outcome-shaped: a mutation
        that happens to trip an unrelated rule would pass while the rule under test was
        dead. Each case below names the wording it expects, so a rule that stops firing
        fails here instead of being covered for by a neighbor.
        """
        self.assertTrue(problems, "checker reported nothing")
        for needle in needles:
            self.assertTrue(
                any(needle in p for p in problems),
                "no complaint mentioning %r; got %r" % (needle, problems),
            )


class CheckerBatteryTests(_ComplaintAssertions, unittest.TestCase):
    """The checker complains about posts that are each wrong in one way.

    Without this, every assertion in LivePostTests passes on an empty directory and
    the module certifies nothing. Each case below mutates exactly one thing in _GOOD.
    """

    def test_the_control_conforms(self) -> None:
        # If this fails, every negative case below is meaningless -- they would be
        # "detecting" a fixture that was already broken.
        self.assertEqual(check_post(_GOOD_STEM, _GOOD), [])

    def _mutated(self, old, new, stem=_GOOD_STEM):
        self.assertIn(old, _GOOD, "fixture drifted; %r no longer present" % old)
        return check_post(stem, _GOOD.replace(old, new, 1))

    def test_missing_field_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("claims_verified: 2026-12-15\n", ""),
            "missing field: claims_verified",
        )

    def test_missing_enable_math_is_caught(self) -> None:
        problems = self._mutated("enable_math: false\n", "")
        self._assert_complains(problems, "missing field: enable_math")
        # Reported once, as missing: the line rule applies only to a post that has the line.
        self.assertFalse(
            [p for p in problems if "enable_math must be one unquoted line" in p], problems
        )

    def test_enable_math_must_be_the_literal_false(self) -> None:
        # A quoted "false" parses to `false` here but is a truthy string to Jekyll, so
        # MathJax still loads; the other spellings are refused for one spelling.
        for value in ("true", '"false"', "'false'", "False", "no", "off", "false # math off"):
            with self.subTest(value=value):
                problems = self._mutated("enable_math: false\n", "enable_math: %s\n" % value)
                self._assert_complains(problems, "enable_math must be one unquoted line")
                self.assertNotIn("missing field: enable_math", problems)

    def test_a_second_enable_math_line_is_caught(self) -> None:
        # The parser, like Jekyll, keeps the last duplicate, so a later line would win.
        for later in ("enable_math: true\n", "enable_math: false\n"):
            with self.subTest(later=later):
                self._assert_complains(
                    self._mutated("claims_verified: 2026-12-15\n", "claims_verified: 2026-12-15\n" + later),
                    "enable_math must be one unquoted line",
                )

    def test_a_dollar_sign_in_the_title_or_description_is_caught(self) -> None:
        # One `$` is refused, not only a pair: a title and a description can be shown
        # together, and the rule is one character to check.
        for old, new, key in (
            ('title: "Introducing', 'title: "$2B and $300M: Introducing', "title"),
            ('title: "Introducing', 'title: "$2B: Introducing', "title"),
            ('description: "A biweekly', 'description: "A $5 biweekly', "description"),
        ):
            with self.subTest(new=new):
                self._assert_complains(self._mutated(old, new), "%s must not contain `$`" % key)

    def test_a_double_quote_in_the_title_or_description_is_caught(self) -> None:
        for old, new, key in (
            ('title: "Introducing', 'title: "Introducing \\"the\\"', "title"),
            ('title: "Introducing', "title: 'Introducing \"the\"", "title"),
            ('description: "A biweekly', 'description: "A \\"biweekly\\"', "description"),
        ):
            with self.subTest(new=new):
                self._assert_complains(self._mutated(old, new), "%s must not contain" % key)

    def test_curly_quotes_in_the_title_are_allowed(self) -> None:
        self.assertEqual(self._mutated('title: "Introducing', 'title: "Introducing \u201cthe\u201d'), [])

    def test_a_dollar_sign_in_the_body_is_not_this_rule(self) -> None:
        # The rule reads title and description only. A `$` in the body is a rendering matter
        # `enable_math: false` handles on the post page.
        self.assertIn("Body.", _GOOD, "fixture drifted; 'Body.' no longer present")
        problems = check_post(_GOOD_STEM, _GOOD.replace("Body.", "Revenue of $5.2 billion and $300 million.", 1))
        self.assertEqual(problems, [])

    def test_typod_field_name_is_caught(self) -> None:
        # The case a containment check would miss: the real field goes absent while a
        # plausible-looking key takes its place. BOTH halves must be reported -- a
        # checker that only notices the stranger never tells you what went missing.
        self._assert_complains(
            self._mutated("claims_verified:", "claims_verifed:"),
            "missing field: claims_verified",
            "unrecognized field: claims_verifed",
        )

    def test_empty_value_is_caught(self) -> None:
        self._assert_complains(
            self._mutated('description: "A biweekly look at what the news says about sportswear brands\' ESG record."', "description:"),
            "empty field: description",
        )

    def test_category_naming_the_subject_instead_of_the_series_is_caught(self) -> None:
        # The documented failure: inferring the category from the post's topic
        # silently drops it out of its own series' filter chip.
        self._assert_complains(
            self._mutated('["sportswear-sustainability-review"]', '["esg"]'),
            "categories must be exactly",
        )

    def test_bare_date_without_offset_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("2026-12-15 09:00:00-0800", "2026-12-15"),
            "a time and an offset",
        )

    def test_date_disagreeing_with_the_filename_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("2026-12-15 09:00:00-0800", "2026-12-16 09:00:00-0800"),
            "does not match the filename",
        )

    def test_missing_kind_tag_is_caught(self) -> None:
        self._assert_complains(self._mutated('"launch"', '"trends"'), "found none")

    def test_digest_is_the_other_kind_tag(self) -> None:
        self.assertEqual(check_post(_GOOD_STEM, _GOOD_DIGEST), [])

    def test_digest_post_missing_its_provenance_is_caught(self) -> None:
        # Retagging the launch control as a digest without the four fields: each is named
        problems = self._mutated('"launch"', '"digest"')
        self._assert_complains(problems, *("missing field: %s" % f for f in sorted(_DIGEST_FIELDS)))

    def test_digest_field_on_a_launch_post_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("featured: false\n", "featured: false\ndigest_model: claude-sonnet-5-5\n"),
            "unrecognized field: digest_model",
        )

    def test_digest_pack_hash_must_be_a_sha256(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, _GOOD_DIGEST.replace("digest_pack_sha256: " + "a" * 64, "digest_pack_sha256: abc123", 1)),
            "digest_pack_sha256 must be",
        )

    def test_digest_previous_pack_accepts_none_and_refuses_other_words(self) -> None:
        old = "digest_previous_pack_sha256: " + "b" * 64
        self.assertEqual(check_post(_GOOD_STEM, _GOOD_DIGEST.replace(old, "digest_previous_pack_sha256: none", 1)), [])
        self._assert_complains(
            check_post(_GOOD_STEM, _GOOD_DIGEST.replace(old, "digest_previous_pack_sha256: first", 1)),
            "digest_previous_pack_sha256 must be",
        )

    def test_digest_prompt_version_must_be_registered(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, _GOOD_DIGEST.replace("digest_prompt_version: v0.1.0", "digest_prompt_version: v9.9.9", 1)),
            "is not in prompts/digest/registry.json",
        )

    def test_digest_model_must_be_the_one_the_version_pins(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, _GOOD_DIGEST.replace("digest_model: claude-sonnet-5-5", "digest_model: claude-haiku-5-5", 1)),
            "is not the model digest prompt v0.1.0 pins",
        )

    def test_digest_model_check_reads_the_versions_config(self) -> None:
        # The pinned model comes from the version's config.json, not a constant: a registry
        # whose v0.1.0 pins another model must accept that model and refuse sonnet
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "v0.1.0").mkdir()
            (root / "registry.json").write_text(json.dumps({"versions": {"v0.1.0": {}}}))
            (root / "v0.1.0" / "config.json").write_text(json.dumps({"model_config": {"model": "claude-haiku-5-5"}}))
            self.assertEqual(
                _digest_version_problems({"digest_prompt_version": "v0.1.0", "digest_model": "claude-haiku-5-5"}, root), []
            )
            self.assertTrue(
                _digest_version_problems({"digest_prompt_version": "v0.1.0", "digest_model": "claude-sonnet-5-5"}, root)
            )

    def test_digest_trend_days_must_be_a_positive_number(self) -> None:
        for bad in ("0", "ninety", "-90", "90.5"):
            with self.subTest(value=bad):
                self._assert_complains(
                    check_post(_GOOD_STEM, _GOOD_DIGEST.replace("digest_trend_days: 90", "digest_trend_days: " + bad, 1)),
                    "digest_trend_days must be",
                )

    def test_digest_prompt_version_must_be_versioned(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, _GOOD_DIGEST.replace("digest_prompt_version: v0.1.0", "digest_prompt_version: latest", 1)),
            "digest_prompt_version must be",
        )

    def test_a_loop_series_field_is_unrecognized(self) -> None:
        # claude-code-loop's contract has claude_code_version_verified; this series
        # makes no claims about Claude Code behavior, so the field is not in the set.
        self._assert_complains(
            self._mutated("featured: false\n", "featured: false\nclaude_code_version_verified: v2.1.0\n"),
            "unrecognized field: claude_code_version_verified",
        )

    def test_two_kind_tags_are_caught(self) -> None:
        self._assert_complains(
            self._mutated('"launch"', '"launch", "digest"'),
            "exactly one kind tag",
        )

    def test_relative_og_image_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("https://frederick-douglas-pearce.github.io/assets", "/assets"),
            "og_image must be an absolute https URL",
        )

    def test_og_card_source_escaping_the_repo_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("posts/images/", "../../posts/images/"),
            "does not escape the repo",
        )

    def test_unversioned_attestation_is_caught(self) -> None:
        # "yes" is the tempting value. It attests nothing checkable.
        self._assert_complains(
            self._mutated("humanizer_pass: v3.0.0", "humanizer_pass: yes"),
            "humanizer_pass must be a vX.Y.Z version",
        )

    def test_declined_attestation_is_accepted(self) -> None:
        # `none` is legitimate: it records a step deliberately skipped, and stays
        # visible in the file instead of being hidden in an allowlist here.
        self.assertEqual(self._mutated("humanizer_pass: v3.0.0", "humanizer_pass: none"), [])

    def test_predates_is_not_accepted(self) -> None:
        # This series has no pre-convention archive, and an empty closed set only
        # invites widening.
        self._assert_complains(
            self._mutated("humanizer_pass: v3.0.0", "humanizer_pass: predates"),
            "humanizer_pass must be a vX.Y.Z version",
        )

    def test_claims_verified_must_be_a_date_not_a_boolean(self) -> None:
        self._assert_complains(
            self._mutated("claims_verified: 2026-12-15", "claims_verified: true"),
            "claims_verified must be the YYYY-MM-DD",
        )

    def test_missing_frontmatter_block_entirely_is_caught(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, "Body with no frontmatter.\n"),
            "no well-formed --- frontmatter block",
        )

    def test_unterminated_frontmatter_block_is_caught(self) -> None:
        self._assert_complains(
            check_post(_GOOD_STEM, "---\nlayout: post\ntitle: x\n"),
            "no well-formed --- frontmatter block",
        )

    def test_bad_filename_is_caught(self) -> None:
        self._assert_complains(
            self._mutated("Body.", "Body.", stem="sustainability-review-launch"),
            "is not YYYY-MM-DD-lowercase-slug",
        )


# Fortnightly windows for the series battery, each issue posted the day after its window ends.
_W1 = ("2026-11-17", "2026-11-30")
_W2 = ("2026-12-01", "2026-12-14")
_W3 = ("2026-12-15", "2026-12-28")
_W4 = ("2026-12-29", "2027-01-11")  # follows _W3; after _W2 it skips a fortnight


class DigestSeriesBatteryTests(_ComplaintAssertions, unittest.TestCase):
    """The series check complains about digest posts and packs that are each wrong in one way.

    LiveSeriesTests passes vacuously until the first digest ships; these cases are the evidence
    the series check works. Packs are written by the builder's own render_pack into a temp dir.
    """

    def setUp(self) -> None:
        from src.digest.pack import render_pack

        self._render_pack = render_pack
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.packs = pathlib.Path(tmp.name)

    def _pack(self, window, name=None, directory=None):
        start, end = window
        body = {"schema_version": "1.0", "window": {"start": start, "end": end, "days": 14}, "tallies": {"n": 1}}
        text = self._render_pack(body)
        (directory or self.packs).joinpath(name or end + ".json").write_text(text, encoding="utf-8")
        return json.loads(text)["content_sha256"]

    def _post(self, day, pack, previous, clock="09:00:00-0800"):
        """A digest post dated ``day``, from _GOOD_DIGEST with its hashes and date replaced."""
        for old in ("date: 2026-12-15 09:00:00-0800", "a" * 64, "b" * 64):
            self.assertIn(old, _GOOD_DIGEST, "fixture drifted; %r no longer present" % old)
        text = (
            _GOOD_DIGEST.replace("date: 2026-12-15 09:00:00-0800", "date: %s %s" % (day, clock), 1)
            .replace("a" * 64, pack, 1)
            .replace("b" * 64, previous, 1)
        )
        return ("%s-sustainability-review" % day, text)

    def _check(self, *posts):
        return _digest_series_problems(list(posts), self.packs)

    def _chain(self, *windows):
        """Packs for ``windows`` and the valid posts that chain through them."""
        posts, previous = [], "none"
        for window in windows:
            pack = self._pack(window)
            day = (datetime.date.fromisoformat(window[1]) + datetime.timedelta(days=1)).isoformat()
            posts.append(self._post(day, pack, previous))
            previous = pack
        return posts

    # -- valid series --------------------------------------------------------------------------

    def test_nothing_committed_is_clean(self) -> None:
        self.assertEqual(self._check(), [])
        self.assertEqual(self._check((_GOOD_STEM, _GOOD)), [])  # a launch post takes no part

    def test_valid_chains_of_one_two_and_three_pass(self) -> None:
        for windows in ((_W1,), (_W1, _W2), (_W1, _W2, _W3), (_W1, _W2, _W4)):
            with self.subTest(windows=windows):
                for path in self.packs.glob("*.json"):
                    path.unlink()
                posts = self._chain(*windows)
                for stem, text in posts:
                    self.assertEqual(check_post(stem, text), [], "fixture post %s broke check_post" % stem)
                self.assertEqual(self._check(*posts, (_GOOD_STEM, _GOOD)), [])

    def test_posts_are_ordered_by_instant_not_input_order(self) -> None:
        self.assertEqual(self._check(*reversed(self._chain(_W1, _W2, _W3))), [])

    def test_posts_are_ordered_by_instant_not_by_filename_or_date_string(self) -> None:
        # A is 2026-12-15 16:00Z, B is 2026-12-16 04:00Z, but B's filename and date string sort
        # first. A string or stem sort would make B the first post.
        one, two = self._pack(_W1), self._pack(_W2)
        a = self._post("2026-12-16", one, "none", clock="01:00:00+0900")
        b = self._post("2026-12-15", two, one, clock="20:00:00-0800")
        self.assertEqual(self._check(b, a), [])

    def test_a_skipped_fortnight_is_allowed(self) -> None:
        # _W2 -> _W4 leaves _W3 unpublished; the predecessor is still the last published pack.
        self.assertEqual(self._check(*self._chain(_W2, _W4)), [])

    # -- committed packs ----------------------------------------------------------------------

    def test_packs_without_posts_are_orphans(self) -> None:
        self._pack(_W1)
        self._assert_complains(self._check(), "pack 2026-11-30.json is not the digest_pack_sha256 of any digest post")

    def test_a_pack_that_is_not_json_is_refused(self) -> None:
        (self.packs / "2026-11-30.json").write_text("{not json", encoding="utf-8")
        self._assert_complains(self._check(), "pack 2026-11-30.json does not parse as JSON")

    def test_a_pack_that_is_not_an_object_is_refused(self) -> None:
        (self.packs / "2026-11-30.json").write_text("[1, 2]", encoding="utf-8")
        self._assert_complains(self._check(), "pack 2026-11-30.json is not a JSON object")

    def test_a_pack_edited_after_it_was_built_is_refused(self) -> None:
        (post,) = self._chain(_W1)
        path = self.packs / "2026-11-30.json"
        pack = json.loads(path.read_text(encoding="utf-8"))
        pack["tallies"]["n"] = 2  # body edited, content_sha256 left alone
        path.write_text(json.dumps(pack), encoding="utf-8")
        self._assert_complains(
            self._check(post),
            "pack 2026-11-30.json: content_sha256",
            "does not match its body",
            "names pack 2026-11-30.json, which failed verification",
        )

    def test_a_pack_not_named_for_its_window_end_is_refused(self) -> None:
        self._pack(_W1, name="2026-12-01.json")
        self._assert_complains(self._check(), "filename must be <window.end>.json (2026-11-30.json)")

    def test_a_compact_window_date_is_refused(self) -> None:
        # date.fromisoformat accepts 20261130 (Python 3.11+), and so would the filename check
        # alone (20261130.json); D052 §6's <end-date>.json and check_predecessor's string
        # comparison need YYYY-MM-DD, which the strict regex enforces.
        self._pack(("20261117", "20261130"))
        self._assert_complains(self._check(), "window.start must be a YYYY-MM-DD date")

    def test_an_inverted_window_is_refused(self) -> None:
        self._pack(("2026-12-14", "2026-11-30"))
        self._assert_complains(self._check(), "window starts 2026-12-14, after it ends 2026-11-30")

    def test_an_end_date_that_is_not_strict_is_refused(self) -> None:
        self._pack(("2026-11-17", "20261130"))
        self._assert_complains(self._check(), "window.end must be a YYYY-MM-DD date")

    def test_a_window_that_is_not_a_calendar_date_is_refused(self) -> None:
        self._pack(("2026-02-01", "2026-02-30"))
        self._assert_complains(self._check(), "window.end '2026-02-30' is not a calendar date")

    def test_a_pack_with_no_window_is_refused(self) -> None:
        (self.packs / "2026-11-30.json").write_text(self._render_pack({"schema_version": "1.0"}), encoding="utf-8")
        self._assert_complains(self._check(), "pack 2026-11-30.json: has no window object")

    def test_a_duplicated_key_is_refused(self) -> None:
        # json.loads keeps the last copy, so the file would show a value the hash does not cover.
        (post,) = self._chain(_W1)
        path = self.packs / "2026-11-30.json"
        path.write_text(path.read_text(encoding="utf-8").replace('"tallies":', '"tallies": {"n": 99},\n  "tallies":', 1), encoding="utf-8")
        self._assert_complains(self._check(post), "pack 2026-11-30.json does not parse as JSON: duplicate key 'tallies'")

    def test_float_digits_past_the_rounding_are_refused(self) -> None:
        # content_hash rounds floats, so this edit keeps the hash; the canonical-form check catches it.
        from src.digest.pack import FLOAT_DIGITS

        body = {"schema_version": "1.0", "window": {"start": _W1[0], "end": _W1[1], "days": 14}, "share": 0.5}
        path = self.packs / "2026-11-30.json"
        path.write_text(self._render_pack(body), encoding="utf-8")
        pack = json.loads(path.read_text(encoding="utf-8"))
        pack["share"] = 0.5 + 10 ** -(FLOAT_DIGITS + 2)
        path.write_text(json.dumps(pack), encoding="utf-8")
        problems = self._check()
        self._assert_complains(problems, "pack 2026-11-30.json: its values are not in canonical form")
        self.assertFalse(any("does not match its body" in p for p in problems), "the hash should still match: %r" % problems)

    def test_a_symlink_into_drafts_is_refused(self) -> None:
        drafts = self.packs / "drafts"
        drafts.mkdir()
        pack = self._pack(_W1, directory=drafts)
        (self.packs / "2026-11-30.json").symlink_to(drafts / "2026-11-30.json")
        problems = self._check(self._post("2026-12-01", pack, "none"))
        self._assert_complains(
            problems,
            "pack 2026-11-30.json is a symlink",
            "digest_pack_sha256 %s matches no committed pack" % pack,
        )

    def test_a_directory_named_like_a_pack_is_refused(self) -> None:
        (self.packs / "2026-11-30.json").mkdir()
        self._assert_complains(self._check(), "pack 2026-11-30.json is not a regular file")

    def test_the_packs_dir_is_the_one_the_builder_publishes_to(self) -> None:
        # The live test reads _PACKS_DIR; a drifted copy would read nothing and stay green.
        spec = importlib.util.spec_from_file_location(
            "build_digest_pack_for_contract", _REPO_ROOT / "scripts" / "build_digest_pack.py"
        )
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        self.assertEqual(_PACKS_DIR.resolve(), builder.PUBLISHED_DIR.resolve())
        self.assertEqual(_PACKS_DIR.resolve(), builder.DRAFTS_DIR.parent.resolve())

    def test_a_pack_under_drafts_is_not_matched(self) -> None:
        drafts = self.packs / "drafts"
        drafts.mkdir()
        pack = self._pack(_W1, directory=drafts)
        self._assert_complains(
            self._check(self._post("2026-12-01", pack, "none")),
            "digest_pack_sha256 %s matches no committed pack" % pack,
        )

    # -- per post ------------------------------------------------------------------------------

    def test_a_post_naming_no_committed_pack_is_refused(self) -> None:
        self._assert_complains(
            self._check(self._post("2026-12-01", "c" * 64, "none")),
            "post 2026-12-01-sustainability-review: digest_pack_sha256 %s matches no committed pack" % ("c" * 64),
        )

    def test_a_previous_hash_naming_no_committed_pack_is_refused(self) -> None:
        one, two = self._pack(_W1), self._pack(_W2)
        self._assert_complains(
            self._check(self._post("2026-12-01", one, "none"), self._post("2026-12-15", two, "d" * 64)),
            "post 2026-12-15-sustainability-review: digest_previous_pack_sha256 %s matches no committed pack" % ("d" * 64),
        )

    # -- series --------------------------------------------------------------------------------

    def test_two_posts_claiming_one_pack_are_refused(self) -> None:
        pack = self._pack(_W1)
        self._assert_complains(
            self._check(self._post("2026-12-01", pack, "none"), self._post("2026-12-02", pack, pack)),
            "pack 2026-11-30.json is the digest_pack_sha256 of more than one digest post",
        )

    def test_two_posts_at_the_same_instant_are_refused(self) -> None:
        # Different offsets, one instant: ordering is by instant, not by the string.
        one, two = self._pack(_W1), self._pack(_W2)
        problems = self._check(
            self._post("2026-12-15", one, "none", clock="23:00:00-0800"),
            self._post("2026-12-16", two, one, clock="07:00:00+0000"),
        )
        self._assert_complains(problems, "are dated the same instant", "series chain not checked")

    def test_a_post_whose_date_does_not_parse_is_not_placed(self) -> None:
        pack = self._pack(_W1)
        self._assert_complains(
            self._check(self._post("2026-12-01", pack, "none", clock="25:00:00-0800")),
            "cannot place post 2026-12-01-sustainability-review in the series",
            "series chain not checked",
        )

    def test_an_unplaceable_post_stops_the_order_dependent_checks(self) -> None:
        # Were the chain to run on, the second post would be taken as first and wrongly told
        # to say none.
        one, two = self._pack(_W1), self._pack(_W2)
        problems = self._check(
            self._post("2026-12-01", one, "none", clock="25:00:00-0800"),
            self._post("2026-12-15", two, one),
        )
        self._assert_complains(problems, "cannot place post 2026-12-01-sustainability-review", "series chain not checked")
        self.assertFalse(any("is the first digest post" in p for p in problems), problems)

    def test_the_first_post_must_say_none(self) -> None:
        one, two = self._pack(_W1), self._pack(_W2)
        self._assert_complains(
            self._check(self._post("2026-12-01", one, two), self._post("2026-12-15", two, one)),
            "post 2026-12-01-sustainability-review is the first digest post",
        )

    def test_a_later_post_saying_none_names_its_predecessor(self) -> None:
        one, two = self._pack(_W1), self._pack(_W2)
        self._assert_complains(
            self._check(self._post("2026-12-01", one, "none"), self._post("2026-12-15", two, "none")),
            "post 2026-12-15-sustainability-review says digest_previous_pack_sha256: none, but it "
            "follows 2026-12-01-sustainability-review",
        )

    def test_pointing_back_to_an_older_pack_is_refused(self) -> None:
        # Membership passes here (the older pack is committed); only the chain rule catches it.
        one, two, three = self._pack(_W1), self._pack(_W2), self._pack(_W3)
        self._assert_complains(
            self._check(
                self._post("2026-12-01", one, "none"),
                self._post("2026-12-15", two, one),
                self._post("2026-12-29", three, one),
            ),
            "post 2026-12-29-sustainability-review points back to an older pack",
        )

    def test_pointing_back_to_a_later_pack_is_refused(self) -> None:
        one, two, three = self._pack(_W1), self._pack(_W2), self._pack(_W3)
        self._assert_complains(
            self._check(
                self._post("2026-12-01", one, "none"),
                self._post("2026-12-15", two, three),
                self._post("2026-12-29", three, two),
            ),
            "post 2026-12-15-sustainability-review: digest_previous_pack_sha256 %s is not the "
            "digest_pack_sha256" % three,
        )

    def test_overlapping_windows_are_refused(self) -> None:
        one, two = self._pack(_W1), self._pack(("2026-11-30", "2026-12-13"))
        self._assert_complains(
            self._check(self._post("2026-12-01", one, "none"), self._post("2026-12-14", two, one)),
            "windows do not advance from post 2026-12-01-sustainability-review to post "
            "2026-12-14-sustainability-review",
        )

    def test_a_back_filled_issue_is_refused(self) -> None:
        # Posted after _W2's issue, but its window is earlier than _W2's.
        one, two = self._pack(_W2), self._pack(_W1)
        self._assert_complains(
            self._check(self._post("2026-12-15", one, "none"), self._post("2026-12-16", two, one)),
            "windows do not advance from post 2026-12-15-sustainability-review",
        )

class DigestChartBatteryTests(_ComplaintAssertions, unittest.TestCase):
    """The committed-post chart check complains about a post whose charts are missing or edited.

    LiveSeriesTests' chart test passes vacuously until the first digest ships; these cases are
    the evidence it works (#359, D064).
    """

    def setUp(self) -> None:
        from src.digest import charts
        from src.digest.pack import render_pack
        from tests.test_digest_charts import DAYS, chart_pack

        self.charts, self.days = charts, DAYS
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.packs = pathlib.Path(tmp.name)
        self.pack = chart_pack()
        (self.packs / (self.pack["window"]["end"] + ".json")).write_text(render_pack(self.pack), encoding="utf-8")

    def _post(self, body):
        head = (
            _GOOD_DIGEST.replace("a" * 64, self.pack["content_sha256"], 1)
            .replace("digest_trend_days: 90", "digest_trend_days: %d" % self.days, 1)
            .replace("Body.\n", "")
        )
        return ("2026-12-08-sustainability-review", head + body)

    def _filled_markers(self):
        return "".join(
            "<!-- digest-chart: %s -->\n<!-- /digest-chart -->\n\n" % i
            for i in self.charts.expected_ids(self.pack, self.days)
        )

    def _filled(self):
        text, missing = self.charts.fill(self._filled_markers(), self.charts.render_blocks(self.pack, self.days))
        self.assertEqual(missing, [])
        return text

    def _check(self, body):
        return _digest_chart_problems([self._post(body)], self.packs)

    def test_a_post_with_every_chart_passes(self) -> None:
        self.assertEqual(self._check(self._filled()), [])

    def test_a_post_with_no_charts(self) -> None:
        self._assert_complains(self._check("Body.\n"), "chart funnel has no marker in the post")

    def test_an_edited_chart(self) -> None:
        self._assert_complains(self._check(self._filled().replace(">159<", ">160<", 1)), "chart funnel does not match the pack")

    def test_a_marker_for_a_brand_with_no_items(self) -> None:
        body = self._filled() + "<!-- digest-chart: brand:Puma -->\n<!-- /digest-chart -->\n"
        self._assert_complains(self._check(body), "brand:Puma names a brand with no items")

    def test_the_pack_is_the_one_the_post_names(self) -> None:
        from src.digest.pack import render_pack
        from tests.test_digest_charts import chart_pack

        later = chart_pack(start="2026-12-07", end="2026-12-20", collected=200)
        (self.packs / "2026-12-20.json").write_text(render_pack(later), encoding="utf-8")
        self.assertEqual(self._check(self._filled()), [])
        wrong, _ = self.charts.fill(
            self._filled_markers(), self.charts.render_blocks(later, self.days))
        self._assert_complains(self._check(wrong), "does not match the pack")

    def test_the_trend_table_is_the_one_the_post_names(self) -> None:
        from src.digest.pack import render_pack
        from tests.test_digest_charts import TABLES, chart_pack

        for path in self.packs.glob("*.json"):
            path.unlink()
        self.pack = chart_pack(tables=TABLES)
        (self.packs / (self.pack["window"]["end"] + ".json")).write_text(render_pack(self.pack), encoding="utf-8")
        stem, text = self._post(self._filled())  # filled from the 91-day table
        text = text.replace("digest_trend_days: %d" % self.days, "digest_trend_days: 182", 1)
        self._assert_complains(_digest_chart_problems([(stem, text)], self.packs), "does not match the pack")

    def test_charts_that_cannot_be_checked_are_reported(self) -> None:
        stem, text = self._post(self._filled())
        text = text.replace("digest_trend_days: %d" % self.days, "digest_trend_days: 182", 1)  # no such table
        self._assert_complains(_digest_chart_problems([(stem, text)], self.packs), "charts not checked")

    def test_a_post_on_no_committed_pack_is_left_to_the_series_check(self) -> None:
        stem, text = self._post("Body.\n")
        self.assertEqual(_digest_chart_problems([(stem, text.replace(self.pack["content_sha256"], "c" * 64))], self.packs), [])


class DigestCheckBatteryTests(_ComplaintAssertions, unittest.TestCase):
    """The committed-post claim check complains about a post whose citations, brand sections or
    quotes fail against its committed pack, and about citation markup on an earlier view.

    LiveSeriesTests' claim-check test passes vacuously until the first digest ships; these cases
    are the evidence it works (#361, D067).
    """

    def setUp(self) -> None:
        from src.digest import refs
        from src.digest.pack import render_pack
        from tests.digest_v4_fixture import DAYS, v4_pack
        from tests.test_digest_sections import post

        self.refs, self.days = refs, DAYS
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.packs = pathlib.Path(tmp.name)
        self.pack = v4_pack()
        (self.packs / (self.pack["window"]["end"] + ".json")).write_text(render_pack(self.pack), encoding="utf-8")
        self.body = post(self.pack).split("\n---\n", 1)[1]

    def _post(self, body, version="v0.3.0", days=None):
        # v0.3.0: the version the fixture body was rendered with (test_digest_render.PROMPT), which
        # its methods footer names
        head = (
            _GOOD_DIGEST.replace("a" * 64, self.pack["content_sha256"], 1)
            .replace("digest_prompt_version: v0.1.0", "digest_prompt_version: %s" % version, 1)
            .replace("digest_trend_days: 90", "digest_trend_days: %s" % (self.days if days is None else days), 1)
            .replace("Body.\n", "")
        )
        return ("2026-12-08-sustainability-review", head + body)

    def _check(self, body, **kw):
        return _digest_check_problems([self._post(body, **kw)], self.packs)

    def test_a_matching_post_passes(self) -> None:
        self.assertEqual(self._check(self.body), [])

    def test_a_renumbered_token(self) -> None:
        old = self.refs.token(["a4"], {"a4": 3})
        self.assertIn(old, self.body)
        body = self.body.replace(old, self.refs.token(["a4"], {"a4": 7}))
        self._assert_complains(self._check(body), "citation numbers are not in order of first citation")

    def test_an_edited_sources_line(self) -> None:
        body = self.body.replace("Times of India", "Times of Indiana", 1)
        self._assert_complains(self._check(body), "the refs block does not match")

    def test_a_broken_section_structure(self) -> None:
        body = self.body.replace("## Sources\n", "## Sources\n\n## Sources\n", 1)
        self._assert_complains(self._check(body), "'## Sources' heading appears 2 times")

    def test_a_token_on_an_earlier_view(self) -> None:
        self._assert_complains(self._check(self.body, version="v0.2.3"), "citation markup (digest-ref) in a file that is not view 4")

    def test_an_earlier_view_with_no_markup_passes(self) -> None:
        self.assertEqual(self._check("Plain prose.\n", version="v0.2.3"), [])

    def test_no_usable_trend_days(self) -> None:
        self._assert_complains(self._check(self.body, days="ninety"), "is not a number of days")

    def test_a_trend_table_the_pack_lacks(self) -> None:
        self._assert_complains(self._check(self.body, days=182), "not checked: ")

    def test_an_uncited_sentence_added_after_a_citation(self) -> None:
        old = self.refs.token(["a4"], {"a4": 3})
        body = self.body.replace("Nike funded community courts." + old, "Nike funded community courts." + old + " Nike also sued.", 1)
        self._assert_complains(self._check(body), "SECTION para", "text in the Nike section cites no article: 'Nike also sued.'")

    def test_an_edited_tag_line(self) -> None:
        body = self.body.replace("_Social · positive_", "_Digital · neutral_", 1)
        self._assert_complains(self._check(body), "the Nike tag line differs from the pack's labels")

    def test_a_quote_finding(self) -> None:
        old = self.refs.token(["a4"], {"a4": 3})
        body = self.body.replace(
            "Nike funded community courts." + old, 'Nike said "it built a hundred courts in a year" there.' + old, 1)
        self._assert_complains(self._check(body), "QUOTE (para", "unmatched: it built a hundred courts in a year")

    def test_a_post_on_no_committed_pack_is_left_to_the_series_check(self) -> None:
        stem, text = self._post(self.body)
        self.assertEqual(_digest_check_problems([(stem, text.replace(self.pack["content_sha256"], "c" * 64))], self.packs), [])

    def test_article_text_copied_without_quotation_marks(self) -> None:
        # #370, D070: an excerpt's wording (art-1, a1) as the section's own prose
        body = self.body.replace(
            "Adidas also appeared in a story about recycled materials.",
            "Jurors found Adidas America responsible for a hostile work environment.",
            1,
        )
        self.assertNotEqual(body, self.body)
        self._assert_complains(
            self._check(body),
            "COPY (para",
            "10 words from a1 excerpt <https://example.com/story-1?a=1&b=2>: "
            "\"Jurors found Adidas America responsible for a hostile work environment\"",
        )

    def test_a_quote_that_drops_its_excerpts_quotation_marks(self) -> None:
        import copy

        from src.digest.pack import render_pack
        from tests.test_digest_changes import rehash
        from tests.test_digest_sections import post

        pack = copy.deepcopy(self.pack)
        pack["articles"][0]["brands"]["Adidas"]["social"]["excerpts"][0] = (
            'Jurors found "Adidas America responsible" for a hostile work environment.'
        )
        pack = rehash(pack)
        for path in self.packs.glob("*.json"):
            path.unlink()
        (self.packs / (pack["window"]["end"] + ".json")).write_text(render_pack(pack), encoding="utf-8")
        self.pack, self.body = pack, post(pack).split("\n---\n", 1)[1]
        self._assert_complains(
            self._check(self.body),
            "QUOTE (para",
            "drops quotation marks: Jurors found Adidas America responsible for a hostile work environment.",
        )

    def test_a_quote_failing_two_ways_lists_both(self) -> None:
        import copy

        from src.digest.pack import render_pack
        from tests.test_digest_changes import rehash
        from tests.test_digest_sections import post

        # The quote's only matching excerpt holds inner marks and does not name Adidas
        pack = copy.deepcopy(self.pack)
        pack["articles"][0]["brands"]["Adidas"]["social"]["excerpts"][0] = (
            'Jurors found "the company responsible" for a hostile work environment.'
        )
        pack = rehash(pack)
        for path in self.packs.glob("*.json"):
            path.unlink()
        (self.packs / (pack["window"]["end"] + ".json")).write_text(render_pack(pack), encoding="utf-8")
        self.pack = pack
        body = post(pack).split("\n---\n", 1)[1].replace(
            '"Jurors found Adidas America responsible for a hostile work environment."',
            '"Jurors found the company responsible for a hostile work environment."',
            1,
        )
        problems = self._check(body)
        self._assert_complains(problems, "excerpt_does_not_name_section_brand: Jurors found the company")
        self._assert_complains(problems, "drops quotation marks: Jurors found the company")

    def test_an_edited_methods_footer(self) -> None:
        short = self.pack["content_sha256"][:12]
        self.assertIn("`%s`" % short, self.body)
        body = self.body.replace("`%s`" % short, "`000000000000`", 1)
        self._assert_complains(self._check(body), "LAYOUT line", "the methods footer differs from the one code writes")

    def test_text_after_the_methods_footer(self) -> None:
        self._assert_complains(
            self._check(self.body + "[x]: https://example.com/x\n"), "LAYOUT line", "text '[x]: https://example.com/x' after the methods footer"
        )

    def test_the_chart_check_reads_placement_on_a_view_4_post(self) -> None:
        import re

        block = re.search(r"<!-- digest-chart: brand:Nike -->\n.*?<!-- /digest-chart -->\n\n", self.body, re.DOTALL).group(0)
        heading = self.refs.brand_heading("Nike")
        body = self.body.replace(block, "", 1).replace(heading, block + heading, 1)
        problems = _digest_chart_problems([self._post(body)], self.packs)
        self._assert_complains(problems, "chart brand:Nike is in the Adidas section")


class PlaceholderBatteryTests(unittest.TestCase):
    """The placeholder check works on posts the live test cannot hold (#360, D065)."""

    def test_a_left_headline_comment_is_caught(self) -> None:
        text = _GOOD + "\n<!-- HEADLINE: A working headline -->\n"
        self.assertEqual(
            _placeholder_problems([("2026-12-15-x", text)]),
            ["post 2026-12-15-x: line %d: the working headline comment is still in the file" % text.count("\n")],
        )

    def test_a_left_owner_note_scaffold_is_caught(self) -> None:
        text = _GOOD + "\n<!-- OWNER NOTE: write a note\n- Nike, Social: x\n-->\n"
        problems = _placeholder_problems([("2026-12-15-x", text)])
        self.assertEqual(len(problems), 1)
        self.assertIn("owner-note scaffold", problems[0])

    def test_the_control_has_none(self) -> None:
        self.assertEqual(_placeholder_problems([("2026-12-15-x", _GOOD)]), [])


if __name__ == "__main__":
    unittest.main()
