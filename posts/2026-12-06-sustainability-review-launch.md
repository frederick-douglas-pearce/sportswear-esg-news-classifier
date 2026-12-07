---
layout: post
title: "The Story Behind the Scorecard: Introducing the Sportswear Sustainability Review"
date: 2026-12-06 09:00:00-0800
description: "The narrative companion to the Sportswear Sustainability Scorecard: a biweekly review of ESG news on 50 sportswear brands, how it's built, and its limits."
categories: ["sportswear-sustainability-review"]
tags: ["esg", "sustainability", "launch"]
og_image: https://frederick-douglas-pearce.github.io/assets/img/sustainability-review-launch-og.png
og_card_source: posts/images/sustainability-review-launch/og-card.png
featured: false
enable_math: false
humanizer_pass: none
claims_verified: none
---

I've always felt most at home outdoors, and growing up in the Pacific Northwest, I know what a big part the sportswear industry plays in the region's economy. Nike was founded in Oregon, and Columbia Sportswear (Portland) and Brooks Running (Seattle) are based here too. Those companies also depend on the places their gear gets used, so I wanted to know what they were doing to protect those places, and what the news said when they fell short.

So in December 2025 I started a project that collects news articles about 50 sportswear and outdoor brands and labels them by ESG topic. ESG stands for environmental, social and governance, the three areas investors and analysts use to judge a company's sustainability, meaning how it affects the world beyond its balance sheet. Environmental covers things like emissions, waste and materials. Social covers workers, communities and diversity. Governance covers how the company is run, from its board to how openly it reports and how it sources. I added a fourth category, digital, for technology and data stories such as a customer data breach or an AI tool for tracing the supply chain.

The first public piece was the [Sportswear Sustainability Scorecard](https://frederick-douglas-pearce.github.io/esg-news/), which has been on my website since January. It ranks brands by the tone of their ESG coverage over the last 14 days, and lets you filter the labeled articles by brand, category and sentiment and read the excerpts behind each label. What it can't do is tell you the story. A brand's score is a number, and to learn why, you have to open the articles one by one.

The Sportswear Sustainability Review is the next step. Every two weeks it takes the same labeled articles and writes up what happened: which stories came up, which brands they concerned, and how they were covered, with a link to each source. You get the fortnight in a few minutes of reading instead of an afternoon in the feed.

This post explains how an issue is made, how to check one, and where the data has its limits.

## What it can and can't answer

The question behind it is narrow. Of the news about these brands, how much concerns environmental, social, governance or digital issues, and how was it covered? Not "which brand is sustainable." A news corpus can't answer that. It can say what journalists reported, and what the pipeline made of it.

That's what the Review reports, with its limits attached.

## What the pipeline does

The Review covers about 50 sportswear and outdoor brands, from Nike and Adidas to Arc'teryx and Black Diamond. Each issue starts from the same chain:

1. **Collect.** Articles come from GDELT and NewsData.io, English language, with two low-quality domains blocked. Queries are by brand name only, not by ESG keywords, so the pipeline isn't pre-selecting for ESG stories.
2. **Filter false brand matches.** "Puma" is also an animal and "Patagonia" is also a region. A classifier and the labeling step both screen these out, along with articles that only mention a brand in passing.
3. **Label per brand.** A Claude model reads each remaining article and, for each brand, assigns ESG categories (Environmental, Social, Governance, Digital) and a sentiment of positive, neutral or negative, with supporting excerpts.
4. **Deduplicate.** Near-identical stories from different outlets are collapsed using sentence embeddings, so one wire story doesn't count five times. Two articles count as duplicates when their similarity is at least 0.56 and they carry exactly the same brand and ESG category labels. I tuned the threshold on 200 hand-labeled pairs, where similarity alone caught about 92% of true duplicates. The label check makes the dedup more cautious. On the 128 of those pairs whose articles are both still labeled, about 86% of the pairs it merges are true duplicates, but it catches only about 67% of them, because two write-ups of the same story often get slightly different labels. So it rarely merges distinct stories, and some duplicates get through, which can count one story more than once.
5. **Build a data pack.** Code, not a model, counts everything and writes one JSON file per issue. The same database state gives the same bytes and the same content hash.
6. **Draft.** A pinned model with a versioned prompt writes the issue from the pack. It receives numbers. It never computes them.
7. **Check.** I check every claim and quote against the pack before anything ships.

The split matters. A model is good at reading prose. It is a poor counter. So the counting is code, and the model's job is to write up numbers it was handed.

## What you get every two weeks

Each issue states its window and its funnel: how many articles mentioned a tracked brand, how many of those were judged to be about the brand's own business, and how many of those had ESG content. The last two give the fortnight's ESG share, so a quiet window shows up as a low share of the coverage rather than an empty page.

Then come the stories, grouped by ESG category, each linked to its source and described as what the source reported. There is a section of positive items, and a longer view over the last 90 days, shown as levels, with rows below a minimum of 5 items left out. The 90-day section is also where per-brand figures appear.

Every issue also carries its methods footer with the window, the sources and the prompt version.

## The limits

I'd rather you read these before the first issue than discover them after.

**Coverage is a sample.** The corpus is what GDELT and NewsData.io returned for these brand names, in English. It is not the industry's ESG news. Quiet supply-chain work that never reaches a journalist or a press release doesn't appear at all. Coverage reflects what journalists and PR teams chose to publish. That selection is worth measuring in its own right. I plan to add the brands' own announcements from their websites, so the Review can show which ones the press picks up and which it ignores.

**The labeled set is small.** A fortnight can contain a handful of distinct labeled stories, and some windows will have no Environmental story at all. Most brands will have too few labeled articles to say anything about, so brand-level figures appear only above a stated minimum n. When a window is thin, the issue says so and doesn't pad.

**Sentiment is a model's label, not a measurement.** It is a Claude model's reading of an article, on a three-point scale, about the brand's conduct as reported. Where I've ruled on an article, my ruling overrides the model's. A label is not a finding about a brand, and "the pipeline labeled this negative" is a different statement from "this brand did something wrong."

**The ESG share measures coverage, not effort.** Negative coverage raises it. A large brand's product and financial news dwarfs its ESG news whatever it does.

**Labels change.** I've corrected and relabeled the set as the prompt improved. Each pack records which prompt versions produced its labels.

## How to check an issue

Every issue's data pack is committed to the repository beside the post, under `data/digest_packs/`, and the post records the pack's hash. Every number in an issue is a field in that file, and every quote must be word-for-word from an excerpt stored for the brand it is credited to. A script checks links and quotes against the pack. I check the rest by hand.

- [The series plan](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/docs/ESG_DIGEST_SERIES.md)
- [The drafting prompt](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/tree/main/prompts/digest/v0.2.3), v0.2.3 at launch. Each issue's methods footer names the version that drafted it, and [the registry](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/prompts/digest/registry.json) names the current one.
- [The repository](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier)

If you find an error, open an issue. Corrections are welcome.

## How it's made, and who stands behind it

An AI model labels the articles. An AI model drafts each issue's body from the pack. I built the pipeline with Claude Code. I don't publish until I've checked the claims, and each post's frontmatter records two manual steps, a style pass and a claim check, which say they were done and not that they were done well. The full statement is in [AI-DISCLOSURE.md](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/AI-DISCLOSURE.md). Mistakes are mine.

News excerpts and quotations belong to their publishers. The prose here is CC BY 4.0 and does not cover them.

The first issue follows shortly.

---

_Drafted with Claude Code. The ideas, claims, and any errors are mine._
