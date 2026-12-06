---
layout: post
title: "Sportswear Sustainability Review: What It Is, and What It Can't Tell You"
date: 2026-12-06 09:00:00-0800
description: "A biweekly look at ESG news on about 50 sportswear and outdoor brands, how each issue is built and checked, and the limits of the data behind it."
categories: ["sportswear-sustainability-review"]
tags: ["esg", "sustainability", "launch"]
og_image: https://frederick-douglas-pearce.github.io/assets/img/sustainability-review-launch-og.png
og_card_source: posts/images/sustainability-review-launch/og-card.png
featured: false
enable_math: false
humanizer_pass: none
claims_verified: none
---

I built a pipeline that reads news about sportswear brands and labels it by ESG category. Then I had to answer a fair question: what is it for?

A classifier that sits in a database helps nobody. So every two weeks I'm publishing what it saw. This is the Sportswear Sustainability Review, and this post explains how an issue is made, how to check one, and where the data runs out.

## Why a series

The question behind it is narrow. Of the news about these brands, how much concerns environmental, social, governance or digital issues, and how was it covered? Not "which brand is sustainable." A news corpus can't answer that. It can say what journalists reported, and what the pipeline made of it.

I would rather publish that with its limits attached than keep it in a table nobody reads.

## What the pipeline does

The Review covers about 50 sportswear and outdoor brands, from Nike and Adidas to Arc'teryx and Black Diamond. Each issue starts from the same chain:

1. **Collect.** Articles come from GDELT and NewsData.io, English language, with two low-quality domains blocked. Queries are by brand name only, not by ESG keywords, so the pipeline isn't pre-selecting for ESG stories.
2. **Filter false brand matches.** "Puma" is also an animal and "Patagonia" is also a region. A classifier and the labeling step both screen these out, along with articles that only mention a brand in passing.
3. **Label per brand.** A Claude model reads each remaining article and, for each brand, assigns ESG categories (Environmental, Social, Governance, Digital) and a sentiment of positive, neutral or negative, with supporting excerpts.
4. **Deduplicate.** Near-identical stories from different outlets are collapsed using sentence embeddings, so one wire story doesn't count five times. The similarity threshold is 0.56, tuned on 200 labeled pairs for about 92% recall at 73% precision. It will occasionally merge distinct stories and occasionally miss a duplicate.
5. **Build a data pack.** Code, not a model, counts everything and writes one JSON file per issue. The same database state gives the same bytes and the same content hash.
6. **Draft.** A pinned model with a versioned prompt writes the issue from the pack. It receives numbers. It never computes them.
7. **Check.** I check every claim and quote against the pack before anything ships.

The split matters. A model is good at reading prose. It is a poor counter. So the counting is code, and the model's job is to write up numbers it was handed.

## What you get every two weeks

Each issue states its window and its funnel: how many articles mentioned a tracked brand, and how many had ESG content among those judged to be about the brand's own business. A quiet fortnight then reads as a finding with a denominator, not a shrug.

Then come the stories, grouped by ESG category, each linked to its source and described as what the source reported. There is a section of positive items, and a longer view over the last 90 days, shown as levels, with rows below a minimum of 5 items left out. The 90-day section is also where per-brand figures appear.

Every issue also carries its methods footer with the window, the sources and the prompt version.

## The limits

I'd rather you read these before the first issue than discover them after.

**Coverage is a sample.** The corpus is what GDELT and NewsData.io returned for these brand names, in English. It is not the industry's ESG news. Quiet supply-chain work that never reaches a journalist or a press release doesn't appear at all. Coverage reflects what journalists and PR teams chose to publish.

**The labeled set is small.** A fortnight can contain a handful of distinct labeled stories, and some windows will have no Environmental story at all. Most brands will have too few labeled articles to say anything about, so brand-level figures appear only above a stated minimum n. When a window is thin, the issue says so and doesn't pad.

**Sentiment is a model's label, not a measurement.** It is a Claude model's reading of an article, on a three-point scale, about the brand's conduct as reported. Where I've ruled on an article, my ruling overrides the model's. A label is not a finding about a brand, and "the pipeline labeled this negative" is a different statement from "this brand did something wrong."

**The ESG share measures coverage, not effort.** Negative coverage raises it. A large brand's product and financial news dwarfs its ESG news whatever it does.

**Labels change.** I've corrected and relabeled the set as the prompt improved. Each pack records which prompt versions produced its labels.

## How to check an issue

Every issue's data pack is committed to the repository beside the post, under `data/digest_packs/`, and the post records the pack's hash. Every number in an issue is a field in that file, and every quote must be word-for-word from an excerpt stored for the brand it is credited to. A script checks links and quotes against the pack. I check the rest by hand.

- [The series plan](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/docs/ESG_DIGEST_SERIES.md)
- [The drafting prompt](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/tree/main/prompts/digest)
- [The repository](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier)

If you find an error, open an issue. Corrections are welcome.

## How it's made, and who stands behind it

An AI model labels the articles. An AI model drafts each issue's body from the pack. I built the pipeline with Claude Code. I don't publish until I've checked the claims, and each post's frontmatter records two manual steps, a style pass and a claim check, which say they were done and not that they were done well. The full statement is in [AI-DISCLOSURE.md](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/AI-DISCLOSURE.md). Mistakes are mine.

News excerpts and quotations belong to their publishers. The prose here is CC BY 4.0 and does not cover them.

The first issue follows shortly.

---

_Drafted with Claude Code. The ideas, claims, and any errors are mine._
