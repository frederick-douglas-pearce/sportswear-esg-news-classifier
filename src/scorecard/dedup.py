"""The scorecard's article deduplication, shared by the website feed and the digest data pack.

Moved from ``scripts/export_website_feed.py`` (#311), which re-exports both functions. With
neither hook given the behavior is unchanged; ``embed`` and ``removed_pairs`` are optional hooks the digest pack uses to
dedup without downloading the sentence-transformer in tests and to record what was removed.
"""

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.data_collection.config import settings


def get_article_labels(article: Any) -> frozenset[tuple[str, str]]:
    """Extract ESG labels from an article as (brand, category) pairs.

    Args:
        article: An article whose ``brand_labels`` each carry ``brand`` and ``evidence`` (each
            evidence row a ``category``): an ``Article`` with the relationship loaded, or a
            record with the same attributes

    Returns:
        Frozenset of (brand, category) tuples for hashable comparison
    """
    labels = set()
    for bl in article.brand_labels:
        for ev in bl.evidence:
            labels.add((bl.brand, ev.category))
    return frozenset(labels)


# What ``embedding_text`` embeds, in words, for the records that state it (the digest pack, D063)
EMBEDDING_TEXT_RULE = "title, a space, then the first 1000 characters of full_content (else description)"


def embedding_text(article: Any) -> str:
    """The text the dedup embeds for an article: its title and the start of its content.

    The one text rule for every similarity the scorecard and the digest pack compute (D063), so the
    dedup and the digest's story groups compare the same thing.
    """
    content = article.full_content or article.description or ""
    # Limit content length to avoid very long texts dominating
    return f"{article.title} {content[:1000]}"


def _novelty_embed(texts: list[str]) -> np.ndarray:
    """Embed with the NoveltyScorer's sentence-transformer, as the scorecard always has."""
    from src.deployment.novelty import NoveltyScorer

    return NoveltyScorer().embed_texts(texts, show_progress=False)


def deduplicate_articles(
    articles: Sequence[Any],
    similarity_threshold: float = settings.dedup_similarity_threshold,
    require_label_match: bool = settings.dedup_require_label_match,
    *,
    embed: Callable[[list[str]], np.ndarray] | None = None,
    removed_pairs: list[tuple[int, int, float]] | None = None,
) -> tuple[Sequence[Any], int]:
    """Deduplicate articles based on content similarity and label matching.

    Embeds with ``embed`` when given, else with the NoveltyScorer's sentence-transformer
    (``NOVELTY_EMBEDDING_MODEL``, default all-MiniLM-L6-v2), to identify duplicate stories across
    different sources.

    Two articles are considered duplicates only if:
    1. Their cosine similarity >= threshold
    2. AND they have identical ESG labels (if require_label_match=True)

    This ensures articles with additional ESG category coverage are preserved,
    even if they cover the same underlying news story. The first article of a duplicate group,
    in input order, is kept.

    Args:
        articles: Articles to deduplicate (``title``, ``full_content``, ``description`` and
            ``brand_labels`` are read)
        similarity_threshold: Cosine similarity above which articles are considered duplicates
        require_label_match: If True, only dedupe articles with identical labels
        embed: Maps texts to an embeddings array; defaults to the NoveltyScorer's model
        removed_pairs: If given, one ``(kept index, removed index, similarity)`` is appended per
            removed article, indexes into ``articles``

    Returns:
        Tuple of (deduplicated articles list, number of duplicates removed)
    """
    if len(articles) <= 1:
        return articles, 0

    from sklearn.metrics.pairwise import cosine_similarity

    logger = logging.getLogger(__name__)

    texts = [embedding_text(article) for article in articles]

    # Pre-compute article labels if label matching is required
    article_labels = None
    if require_label_match:
        article_labels = [get_article_labels(article) for article in articles]

    logger.info(f"Computing embeddings for {len(articles)} articles...")
    embeddings = (embed or _novelty_embed)(texts)

    # Compute pairwise similarities
    sim_matrix = cosine_similarity(embeddings)

    # Greedy clustering: keep first article, mark similar ones as duplicates
    keep_indices = []
    seen = set()
    label_mismatch_preserved = 0  # Track articles kept due to different labels

    for i in range(len(articles)):
        if i in seen:
            continue
        keep_indices.append(i)
        # Mark all similar articles as duplicates (seen)
        for j in range(i + 1, len(articles)):
            if j in seen:
                continue
            if sim_matrix[i, j] >= similarity_threshold:
                # Check label matching if required
                if require_label_match and article_labels:
                    if article_labels[i] != article_labels[j]:
                        # Different labels - not a duplicate, preserve this article
                        label_mismatch_preserved += 1
                        continue
                seen.add(j)
                if removed_pairs is not None:
                    removed_pairs.append((i, j, float(sim_matrix[i, j])))

    deduplicated = [articles[i] for i in keep_indices]
    duplicates_removed = len(articles) - len(deduplicated)

    if duplicates_removed > 0 or label_mismatch_preserved > 0:
        logger.info(
            f"Deduplication: {len(articles)} -> {len(deduplicated)} articles "
            f"({duplicates_removed} duplicates removed at threshold {similarity_threshold}"
            f"{f', {label_mismatch_preserved} preserved due to different labels' if label_mismatch_preserved else ''})"
        )

    return deduplicated, duplicates_removed
