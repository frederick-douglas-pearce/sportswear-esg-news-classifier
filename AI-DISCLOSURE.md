# AI use in this repository

This repository collects news about sportswear and outdoor brands, labels it by ESG category with an
LLM, trains classifiers on those labels, and publishes what it finds: the `/esg-news` page and
scorecard on my site, and the Sportswear Sustainability Review blog series under
[`posts/`](posts/). AI is part of the product here, not only of how it was built, so the
collaboration is worth stating plainly.

In creating this repository, I collaborated with **Claude Code** (Anthropic's CLI, running Claude
models) to design, implement and test the code, draft and revise its documentation, and review
changes before merge. I affirm that all AI-generated and co-created content underwent review and
evaluation. The final output reflects my understanding, expertise, and intended meaning. While AI
assistance was instrumental, I retain full responsibility for the content, its accuracy, and its
presentation. This disclosure is made in the spirit of transparency and to acknowledge the role of
AI in the creation process.

## The arrangement, stated plainly

- **The labels are an LLM's, checked by me.** Each article's ESG categories and sentiment come from
  a Claude model under a versioned prompt (`prompts/labeling/`). I review samples of them, and where
  I rule on an article my ruling overrides the model's (`HUMAN_RULINGS` in
  `src/data_collection/provenance.py`). A label is a model's reading of a news article, not a
  finding about a brand.
- **Claude Code builds and reviews the code.** Work on this repository runs through issues and pull
  requests; I approve plans and merges.
- **A human owns every published claim.** A post ships only by a merge I make, and its frontmatter
  records two manual steps (below). Neither the model that labels the news nor the one that helps
  write the code decides what is published.

## What each post records

The contract is in [`posts/README.md`](posts/README.md) and enforced on every CI run by
[`tests/test_posts_frontmatter.py`](tests/test_posts_frontmatter.py):

- `humanizer_pass` — the version of the humanizer pass run on the prose, or `none` if it was
  skipped.
- `claims_verified` — the date I checked the post's claims against their sources, or `none`.

**What those attestations do and do not claim:** each records that a manual, judgment-heavy step was
*performed*. Neither asserts that the work was done *well*. What the check can do is make an
omission visible before merge instead of after publication.

How a Sportswear Sustainability Review issue is drafted is stated once, in the launch post
([`posts/2026-12-06-sustainability-review-launch.md`](posts/2026-12-06-sustainability-review-launch.md):
steps 6 and 7 and "How it's made, and who stands behind it"); from issue 2 on, an issue adds a note
only when it departs from that method (D081 §8). This file does not restate it.

## Third-party material

The news articles this repository collects belong to their publishers. Quotations and excerpts in
posts and data are theirs; see [`LICENSE`](LICENSE) and [`LICENSE-prose.md`](LICENSE-prose.md).

## Errors

Mistakes here are mine. Corrections are welcome as
[issues](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues).

## Why this file exists

The framing follows the Diligence competency in Anthropic's
[AI Fluency: Framework & Foundations](https://academy.claude.com/courses/ai-fluency-framework-foundations)
course, and specifically its guidance on
[writing an AI diligence statement](https://academy.claude.com/tutorials/writing-an-ai-diligence-statement):
name the tool, name the tasks, describe the review, and stand behind the result.

**This repository is not affiliated with, or endorsed by, Anthropic,** or with any brand it reports
on.
