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
humanizer_pass: v3.0.0
claims_verified: 2026-12-31
---

I've always felt most at home outdoors, and growing up in the Pacific Northwest, I know what a big part the sportswear industry plays in the region's economy. Nike was founded in Oregon, and Columbia Sportswear (Portland) and Brooks Running (Seattle) are based here too. Those companies also depend on the places their gear gets used, so I wanted to know what they were doing to protect those places, and what the news said when they fell short.

So in December 2025 I started a project that collects news articles about 50 sportswear and outdoor brands and labels them by ESG topic. ESG stands for environmental, social and governance, the three areas investors and analysts use to judge a company's sustainability, meaning how it affects the world beyond its balance sheet now, and in the future. Environmental covers things like emissions, waste and materials. Social covers workers, communities and diversity. Governance covers how the company is run, from its board to how openly it reports and how it sources. I added a fourth category, digital, for technology and data stories such as a customer data breach or an AI tool for tracing the supply chain.

The first public piece was the [Sportswear Sustainability Scorecard](https://frederick-douglas-pearce.github.io/esg-news/), which has been on my website since January. It ranks brands by a score built from their ESG coverage over the last 14 days, and lets you filter the labeled articles by brand, category and sentiment and read the excerpts behind each label. A brand's score is a number, though, and to learn why it ranks where it does, you have to open the articles one by one.

The Sportswear Sustainability Review is the next step. Every two weeks it takes the same labeled articles and writes up what happened: which stories came up, which brands they concerned, and how they were covered, with a link to each source. You get the fortnight in a few minutes of reading instead of an afternoon in the feed.

This post explains how an issue is made, how to check one, and where the data has its limits.

## What it can and can't answer

Out of all the news articles collected about these brands, how many report on environmental, social, governance or digital issues, and how were they covered? A news corpus can't tell you which brand is sustainable. It can tell you what journalists reported and what the pipeline made of it, and that is what the Review reports.

## What the pipeline does

The Review covers 50 sportswear and outdoor brands, from Nike and Adidas to Arc'teryx and Black Diamond. Each issue starts from the same chain:

1. **Collect.** Articles come from GDELT and NewsData.io, English language, with two low-quality domains blocked. The pipeline finds them by brand name, not by ESG keywords, so it isn't pre-selecting for ESG stories. The [collection notes](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/docs/COLLECTION.md) describe how each source is read.
2. **Filter false brand matches.** "Puma" is also an animal and "Patagonia" is also a region. A classifier and the labeling step both screen these out, along with articles that only mention a brand in passing.
3. **Label per brand.** A Claude model reads each remaining article and, for each brand, assigns ESG categories (Environmental, Social, Governance, Digital), with a sentiment of positive, neutral or negative for each category, and quotes supporting excerpts. Code then finds each excerpt in the stored article text: word for word where it can, otherwise by fuzzy matching combined with embedding similarity. A cross-encoder model scores each match, and the scorecard page lists each label's excerpts in order of that score.
4. **Deduplicate.** Near-identical stories from different outlets are collapsed using sentence embeddings, so one wire story doesn't count five times. Two articles count as duplicates when their similarity is at least 0.56 and they carry exactly the same brand and ESG category labels. I tuned the threshold on 200 hand-labeled pairs using similarity alone, which caught about 92% of true duplicates. The label check gives up some of that catch to avoid wrong merges, because two write-ups of the same story often get slightly different labels. On the 128 of those pairs whose articles are both still labeled, the dedup with the label check catches about two thirds of the true duplicates, and about six in seven of the pairs it merges are true duplicates. Its more common error is letting a duplicate through, which counts one story more than once.
5. **Build a data pack.** Code counts everything and writes one JSON file per issue. The same database state, arguments and software environment give the same bytes and the same content hash.
6. **Draft.** A pinned model with a versioned prompt writes each brand's news from the articles in the pack and proposes a headline. It isn't given the pipeline's counts and is told not to count. Code writes the pipeline's counts, the charts and the Sources list. Claude Code drafts the title and my opening note and makes the edits I ask for in the brand sections, and I choose and edit all of it.
7. **Check.** Before anything ships, I check every claim and quote against the pack, and any detail taken from the full text of a linked article against that article.

Models read prose well and count badly, which is why code does all the counting, and the model is told not to.

## What you get every two weeks

Each issue opens with a headline and a short note from me that points out the positive news. Below it, a funnel chart shows the two-week window in three bars with counts: articles that mentioned a tracked brand, the ones the pipeline judged to be about the brands themselves, and the ones about ESG topics. These counts are taken before near-duplicate stories are removed. A row of links then takes you to the brands in that issue.

The news itself is arranged by brand, because most readers come looking for particular brands. "What the news said" has a section for each brand that had ESG news in the window, in alphabetical order. Each section shows the brand's ESG categories and sentiment, then that brand's news. Near-duplicates are already removed (step 4), and articles the pipeline matches as covering the same story are written up together. Numbered citations point to a single Sources list after the brand sections, so you can read the original for any claim.

Each brand's section also has a chart of that brand's ESG items over the last 91 days (13 weeks): one mark per article and ESG category, so an article about two categories shows twice, arranged by category. Sentiment shows in the shape of the mark as well as its color, and the items from this issue are ringed. Near the end, "The last 13 weeks" charts the weekly count of articles about the brands themselves, across all brands, with the ESG part in color and near-duplicates removed. Every issue closes with its methods footer: the window, the counts, where the articles came from, the prompt versions and a short form of the data pack's hash.

## The limits

**Coverage is a sample.** The corpus is what GDELT's records and NewsData.io's search matched to these brand names, in English. It is not the industry's ESG news. Quiet supply-chain work that never reaches a journalist or a press release doesn't appear at all. Coverage reflects what journalists and PR teams chose to publish. That selection is worth measuring in its own right. I plan to add the brands' own announcements from their websites, so the Review can show which ones the press picks up and which it ignores.

**The labeled set is small.** A fortnight can contain a handful of distinct labeled stories, and some windows will have no Environmental story at all. Each brand in an issue gets its counts shown, but over 91 days many brands have few items. The caption under each brand's chart gives its counts by category, and adds "too few to call a trend" where a category has fewer than 5 items. The issue never describes a brand's trend in words. When a window is thin, the counts show it, and the issue doesn't pad.

**Sentiment is a model's label, not a measurement.** It is a Claude model's reading of an article, on a three-point scale, about the brand's conduct as reported. When the labels on one article disagree about the sentiment for the same brand and category, the issue shows it as mixed. Where I've ruled on an article, my ruling overrides the model's. "The pipeline labeled this negative" is a different statement from "this brand did something wrong."

**ESG counts measure coverage, not effort.** Negative coverage raises them.

**Labels change.** I've corrected and relabeled the set as the prompt improved. Each pack records which prompt versions produced its labels.

## How to check an issue

Every issue's data pack is committed to the repository beside the post, under `data/digest_packs/`, and the post names the pack by its hash. The counts, the charts and each brand's category tags in an issue are computed by code from that file, and every quote must be word-for-word from an excerpt stored in it for the brand it is credited to. A script checks the charts, tags, links and quotes against the pack, and I check everything else by hand. Other figures and details come from the articles, either from the text the pack holds or from the full text of the linked article. The full text isn't in the repository, so no script can check a detail taken from it: I check each against its article, and you can too by following the citation.

- [The series plan](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/docs/ESG_DIGEST_SERIES.md)
- [The drafting prompt](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/tree/main/prompts/digest/v0.3.1), v0.3.1 for the format issues ship in (v0.2.3 at launch). Each issue's methods footer names the version that drafted it, and [the registry](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/prompts/digest/registry.json) names the current one.
- [The repository](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier)

If you find an error, open an issue. Corrections are welcome.

## How it's made, and who stands behind it

AI models label the articles and draft each issue's news sections from the pack. Claude Code drafts each issue's title and my opening note and edits the brand sections as I direct. I built the pipeline with Claude Code. I don't publish until I've checked the claims, and each post's frontmatter records two manual steps, a style pass and a claim check, which say they were done and not that they were done well. The full statement is in [AI-DISCLOSURE.md](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/AI-DISCLOSURE.md).

News excerpts and quotations belong to their publishers. The prose here is CC BY 4.0 and does not cover them.

[The first issue](https://frederick-douglas-pearce.github.io/blog/2026/sustainability-review-2026-12-27/), covering December 14 to 27, 2026, is out.

## Revisions

- **2026-12-15.** The format changed before the first issue shipped: news by brand instead of by ESG category, a funnel chart, a chart for each brand over 91 days and a weekly chart across brands in place of the 90-day view, and no separate section for positive news.
- **2026-12-26.** Since 2026-12-19, the pipeline reads GDELT's bulk news files, matching brand names in each article's title and the names GDELT extracts, instead of searching GDELT by brand name. The collection step and the limits describe that.
- **2026-12-31.** The post links the first issue, and step 3 says how each label's excerpts are matched to the article text.
- **2027-01-01.** Steps 6 and 7, "How to check an issue" and "How it's made, and who stands behind it" describe how issues are made, starting with the first: Claude Code drafts the title and my opening note, and some details come from the full text of a linked article, which I check against that article.

---

_Drafted with Claude Code. The ideas, claims, and any errors are mine._
