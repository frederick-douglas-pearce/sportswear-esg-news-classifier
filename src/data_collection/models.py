"""SQLAlchemy models for ESG news database."""

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


VALID_LABELING_STATUSES = [
    "pending",
    "chunked",
    "embedded",
    "labeled",
    "skipped",
    "false_positive",
    "unlabelable",
    "deduplicated",
]

# Reasons the labeling pipeline stores in articles.labeling_error with a 'skipped' status.
# Stored rows can only be matched by this literal text, so never reword one (#154, #192).
SKIP_INSUFFICIENT_CONTENT = "Insufficient content"
SKIP_NO_BRANDS = "No brands mentioned"
# The reply has no brand analysis that states a verdict: an empty brand_analyses, or entries
# that set neither is_sportswear_brand nor an applicable category (#192)
SKIP_NO_ESG_CONTENT = "No ESG content found"
SKIP_NO_SPORTSWEAR_BRAND = "No sportswear brand ESG content"
SKIP_NO_ESG_CATEGORIES = "No ESG categories apply to sportswear brands"
# Every brand the reply judged is not sportswear, but it left out a brand that was sent, so
# the article-level negative is unverified (#192, D032)
SKIP_INCOMPLETE_JUDGMENT = "Some brands not judged; the rest not sportswear"

# Skips whose reply, or lack of one, does not establish whether the article has a sportswear
# brand. "No sportswear brand ESG content" is here too: no pipeline path writes it
# (src/labeling/disposition.py has no branch for it), and listing it keeps it from ever
# counting as a judged positive (D030).
UNJUDGED_SKIP_REASONS = frozenset({
    SKIP_INSUFFICIENT_CONTENT,
    SKIP_NO_BRANDS,
    SKIP_NO_ESG_CONTENT,
    SKIP_NO_SPORTSWEAR_BRAND,
    SKIP_INCOMPLETE_JUDGMENT,
})
# The one skip that follows an explicit sportswear judgment by the LLM.
JUDGED_SKIP_REASONS = frozenset({SKIP_NO_ESG_CATEGORIES})

# The scrape_error of an article whose scraped content names none of its brands_mentioned outside a
# cookie notice (#273; a notice that names the brand does not count): the scraper stores it as
# 'skipped' (#227), and scripts/triage_no_brand_content.py moves stored rows like it to the same
# state. Select both with `scrape_error = SCRAPE_NO_BRAND_ERROR`. Never reword it.
SCRAPE_NO_BRAND_ERROR = "No expected brand in scraped content"

# Prefix of the reason a title duplicate is stored with ('deduplicated' status); the id of the
# article it duplicates follows. Never reword it.
DEDUP_REASON_PREFIX = "Duplicate title"

# Prefixes of the errors the labeler stores in articles.labeling_error with a 'failed' status for
# a reply the model declined, and for one that stopped at max_tokens and did not parse. The rest of
# the message (refusal category, the cap) follows the prefix. Neither is retried: select them with
# `labeling_error LIKE '<prefix>%'` (#212). Never reword one.
FAILED_REFUSAL_PREFIX = "Model declined the request"
FAILED_MAX_TOKENS_PREFIX = "Reply stopped at max_tokens"

# Reasons scripts/cleanup_false_positives.py stores with a 'false_positive' status: a hand-picked
# list of ids, and a keyword-pattern sweep (the prefix is followed by the brand and the pattern).
FP_REASON_MANUAL = "Manually marked as false positive"
# Reason scripts/fix_label.py --manual stores with a 'skipped' status: a human ruled the article
# sportswear with no ESG category (#234). FP_REASON_MANUAL is its marker for 'false_positive'.
# Not a SKIP_* constant: no pipeline path writes it. Never reword it.
MANUAL_SKIP_REASON = "Manually ruled: sportswear, no ESG category"
FP_REASON_AUTO_DETECTED_PREFIX = "Auto-detected:"

# classifier_predictions.action_taken values the FP pre-filter writes.
FP_ACTION_SKIPPED_LLM = "skipped_llm"
FP_ACTION_CONTINUED_TO_LLM = "continued_to_llm"
FP_ACTION_FAILED = "failed"
FP_ACTION_DISABLED = "fp_classifier_disabled"
FP_ACTIONS = frozenset({
    FP_ACTION_SKIPPED_LLM,
    FP_ACTION_CONTINUED_TO_LLM,
    FP_ACTION_FAILED,
    FP_ACTION_DISABLED,
})


class Article(Base):
    """News article from NewsData.io API."""

    __tablename__ = "articles"
    __table_args__ = (
        # Case-insensitive unique constraint on title to prevent duplicate articles
        Index("ix_articles_title_lower", text("lower(title)"), unique=True),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id = Column(String(255), unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False)
    description = Column(Text)
    full_content = Column(Text)
    url = Column(String(2048), nullable=False)
    image_url = Column(String(2048))
    published_at = Column(DateTime)
    source_name = Column(String(255))
    source_url = Column(String(2048))
    language = Column(String(10))
    country = Column(ARRAY(String(50)))
    category = Column(ARRAY(String(50)))
    keywords = Column(ARRAY(String(255)))
    brands_mentioned = Column(ARRAY(String(100)))
    raw_response = Column(JSON)
    scrape_status = Column(String(20), default="pending")
    scrape_error = Column(Text)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    scraped_at = Column(DateTime)
    embedding = Column(Vector(1536))

    # Labeling status tracking
    # Valid statuses defined in VALID_LABELING_STATUSES
    labeling_status = Column(String(20), default="pending")
    labeling_error = Column(Text)
    labeled_at = Column(DateTime(timezone=True))
    skipped_at = Column(DateTime(timezone=True))  # Timestamp when article was skipped (for future relabeling)

    # Relationships
    chunks = relationship("ArticleChunk", back_populates="article", cascade="all, delete-orphan")
    brand_labels = relationship("BrandLabel", back_populates="article", cascade="all, delete-orphan")
    classifier_predictions = relationship(
        "ClassifierPrediction", back_populates="article", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Article(article_id={self.article_id!r}, title={self.title[:50]!r}...)>"


class CollectionRun(Base):
    """Log of each data collection run.

    One run fetches from one source (D075). The source and fetch columns come from migration 010
    (#391): every one is nullable with no default, so NULL on a row means not recorded. A row
    written before 010 has NULL in every one; a run killed before it completed keeps its `source`
    and `run_mode` (written at creation) and has NULL counts. The scrape columns count the
    shared pending-scrape queue, not the run's source.
    """

    __tablename__ = "collection_runs"
    __table_args__ = (
        Index("ix_collection_runs_source_started_at", "source", "started_at"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    started_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    completed_at = Column(DateTime(timezone=True))
    # Superseded by fetches_attempted; written at completion from the same count for call-unit
    # runs, NULL for file runs (a run killed before it completed keeps the insert default 0)
    api_calls_made = Column(Integer, default=0)
    articles_fetched = Column(Integer, default=0)  # Rows inserted as new
    articles_duplicates = Column(Integer, default=0)
    articles_scraped = Column(Integer, default=0)
    articles_scrape_failed = Column(Integer, default=0)
    status = Column(String(20), default="running")
    error_message = Column(Text)
    notes = Column(Text)  # For annotations, cleanup records, etc.
    # Per-source fetch metrics (#391, D075; fetch_failures.SOURCE_UNITS, SourceRunMetrics)
    source = Column(String(20))
    run_mode = Column(String(10))
    fetches_attempted = Column(Integer)
    fetches_succeeded = Column(Integer)
    fetch_failures = Column(JSONB)
    fetches_retried = Column(Integer)
    retries_recovered = Column(Integer)
    articles_returned = Column(Integer)
    articles_unparseable = Column(Integer)
    articles_dropped = Column(JSONB)

    def __repr__(self) -> str:
        return f"<CollectionRun(id={self.id!r}, status={self.status!r})>"


# What the bulk path decided about one GKG file (#392, D076)
GKG_FILE_STATUSES = ("processed", "refused", "failed")


class GkgFile(Base):
    """One GKG file the bulk GDELT path has resolved (#392, D076).

    One row per listed stamp: `processed` (its articles were saved in the same transaction),
    `refused` (the parser refused it, or its listed size is over the parser's limit; not retried,
    deleting the row re-queues it while its stamp is inside the live window) or `failed` (download,
    md5, or an exception while the file was read or saved; retried by later live runs, at most a
    quarter of each run's file bound, at least one). Built by migration
    011 and by `init_db`, identically
    (tests/test_gkg_collector_db.py::test_migration_011_builds_what_the_model_builds).
    """

    __tablename__ = "gkg_files"
    __table_args__ = (
        CheckConstraint("status IN ('processed', 'refused', 'failed')", name="ck_gkg_files_status"),
        CheckConstraint("run_mode IN ('live', 'backfill')", name="ck_gkg_files_run_mode"),
        Index("ix_gkg_files_processed_at", "processed_at"),
    )

    stamp = Column(String(14), primary_key=True)  # YYYYMMDDHHMMSS, UTC; sorts as time
    url = Column(Text, nullable=False)
    size = Column(BigInteger, nullable=False)
    md5 = Column(String(32), nullable=False)
    status = Column(String(10), nullable=False)
    failure = Column(String(20))  # FetchFailure value, or "error" for an exception while the file was read or saved
    attempts = Column(Integer, nullable=False)
    articles_returned = Column(Integer)  # the parser's brand-matched articles, before the filters
    rows_unparseable = Column(Integer)
    run_id = Column(UUID(as_uuid=True), ForeignKey("collection_runs.id"))
    run_mode = Column(String(10), nullable=False)  # of the run that first claimed the file; never changed
    processed_at = Column(DateTime(timezone=True))  # when this row was last resolved

    def __repr__(self) -> str:
        return f"<GkgFile(stamp={self.stamp}, status={self.status})>"


# =============================================================================
# Labeling Models
# =============================================================================


class ArticleChunk(Base):
    """Chunked article text for embeddings and evidence retrieval."""

    __tablename__ = "article_chunks"
    __table_args__ = (
        Index("ix_article_chunks_article_id", "article_id"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id = Column(UUID(as_uuid=True), ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)  # Order within article (0-indexed)
    chunk_text = Column(Text, nullable=False)
    char_start = Column(Integer, nullable=False)  # Start position in full_content
    char_end = Column(Integer, nullable=False)  # End position in full_content
    token_count = Column(Integer)  # Approximate token count
    embedding = Column(Vector(1536))  # text-embedding-3-small
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationships
    article = relationship("Article", back_populates="chunks")
    evidence = relationship("LabelEvidence", back_populates="chunk")

    def __repr__(self) -> str:
        return f"<ArticleChunk(article_id={self.article_id!r}, index={self.chunk_index})>"


class BrandLabel(Base):
    """Per-brand ESG labels with sentiment for an article."""

    __tablename__ = "brand_labels"
    __table_args__ = (
        Index("ix_brand_labels_article_id", "article_id"),
        Index("ix_brand_labels_brand", "brand"),
        Index("ix_brand_labels_labeled_by", "labeled_by"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id = Column(UUID(as_uuid=True), ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    brand = Column(String(100), nullable=False)

    # Top-level ESG categories (boolean: applies or not)
    environmental = Column(Boolean, default=False)
    social = Column(Boolean, default=False)
    governance = Column(Boolean, default=False)
    digital_transformation = Column(Boolean, default=False)

    # Sentiment per category (-1=negative, 0=neutral, 1=positive, NULL=not applicable)
    environmental_sentiment = Column(SmallInteger)
    social_sentiment = Column(SmallInteger)
    governance_sentiment = Column(SmallInteger)
    digital_sentiment = Column(SmallInteger)

    # Confidence and metadata
    confidence_score = Column(Float)
    reasoning = Column(Text)  # LLM's explanation for the classification

    # Labeling provenance
    labeled_by = Column(String(50), nullable=False)  # 'claude-sonnet', 'human', 'classifier-v1'
    model_version = Column(String(100))  # e.g., 'claude-3-5-sonnet-20241022'
    prompt_version = Column(String(20))  # e.g., 'v1.0.0' - prompt template version used
    labeled_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Human review tracking
    human_reviewed = Column(Boolean, default=False)
    human_reviewer = Column(String(100))
    reviewed_at = Column(DateTime(timezone=True))

    # Relationships
    article = relationship("Article", back_populates="brand_labels")
    evidence = relationship("LabelEvidence", back_populates="brand_label", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<BrandLabel(article_id={self.article_id!r}, brand={self.brand!r})>"


class LabelEvidence(Base):
    """Supporting text excerpts that justify a label assignment."""

    __tablename__ = "label_evidence"
    __table_args__ = (
        Index("ix_label_evidence_brand_label_id", "brand_label_id"),
        Index("ix_label_evidence_category", "category"),
        Index("ix_label_evidence_rerank_score", "rerank_score"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    brand_label_id = Column(UUID(as_uuid=True), ForeignKey("brand_labels.id", ondelete="CASCADE"), nullable=False)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("article_chunks.id", ondelete="SET NULL"))
    category = Column(String(30), nullable=False)  # environmental, social, governance, digital_transformation
    excerpt = Column(Text, nullable=False)  # Extracted quote from article
    relevance_score = Column(Float)  # Initial matching score (0.0 to 1.0), combined fuzzy+embedding
    rerank_score = Column(Float)  # Cross-encoder rerank score (0.0 to 1.0)
    match_method = Column(String(20))  # How evidence was matched: exact, fuzzy, embedding, combined, none
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationships
    brand_label = relationship("BrandLabel", back_populates="evidence")
    chunk = relationship("ArticleChunk", back_populates="evidence")

    def __repr__(self) -> str:
        return f"<LabelEvidence(brand_label_id={self.brand_label_id!r}, category={self.category!r})>"


class BrandJudgment(Base):
    """What the latest LLM reply judged each sent brand to be (D038).

    One row per sent brand the reply judged with a content type (prompt v1.12.0 and later, D037),
    on every outcome the LLM decides, labeled or not; replaced when the article is labeled again.
    `brand_labels` keeps only sportswear brands with an ESG category, so this is the only record
    of a `product`, `financial` or non-sportswear brand. The sportswear verdict is not stored: it
    derives from `content_type` (CONTENT_TYPE_RULES in src/labeling/models.py).
    """

    __tablename__ = "brand_judgments"
    __table_args__ = (
        Index("ix_brand_judgments_article_brand", "article_id", "brand", unique=True),
        Index("ix_brand_judgments_brand_content_type", "brand", "content_type"),
        Index("ix_brand_judgments_labeling_run_id", "labeling_run_id"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id = Column(UUID(as_uuid=True), ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    labeling_run_id = Column(UUID(as_uuid=True), ForeignKey("labeling_runs.id"), nullable=False)
    brand = Column(String(100), nullable=False)  # as sent (articles.brands_mentioned), not as replied
    content_type = Column(String(20), nullable=False)  # a ContentType value (src/labeling/models.py)
    reasoning = Column(Text, nullable=False)
    confidence = Column(Float)
    # ESG categories the reply gave that the content type dropped (D037); names only
    gated_categories = Column(ARRAY(String), nullable=False, default=list)
    prompt_version = Column(String(20), nullable=False)
    model = Column(String(100), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    def __repr__(self) -> str:
        return f"<BrandJudgment(article_id={self.article_id!r}, brand={self.brand!r}, content_type={self.content_type!r})>"


class LabelingRun(Base):
    """Log of each labeling batch run."""

    __tablename__ = "labeling_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    started_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    completed_at = Column(DateTime(timezone=True))
    articles_processed = Column(Integer, default=0)
    # Per-outcome breakdown, so a run row describes itself without needing the
    # script's stdout (issue #81)
    articles_labeled = Column(Integer, default=0)
    articles_skipped = Column(Integer, default=0)
    articles_false_positive = Column(Integer, default=0)
    articles_failed = Column(Integer, default=0)
    articles_deduplicated = Column(Integer, default=0)
    # Raised before any status update, so still pending and retryable —
    # unlike articles_failed, which are spent
    articles_left_pending = Column(Integer, default=0)
    # LLM replies that left out a sent brand (#192); NULL on runs before it was recorded
    incomplete_replies = Column(Integer)
    brands_labeled = Column(Integer, default=0)
    chunks_created = Column(Integer, default=0)
    embeddings_generated = Column(Integer, default=0)
    llm_calls_made = Column(Integer, default=0)
    total_input_tokens = Column(Integer, default=0)
    total_output_tokens = Column(Integer, default=0)
    estimated_cost_usd = Column(Float)
    status = Column(String(20), default="running")  # running, success, partial, failed
    error_message = Column(Text)
    config = Column(JSON)  # Store run configuration

    # Prompt versioning
    prompt_version = Column(String(20))  # e.g., 'v1.0.0'
    prompt_system_hash = Column(String(12))  # SHA256 hash prefix for verification
    prompt_user_hash = Column(String(12))  # SHA256 hash prefix for verification

    def __repr__(self) -> str:
        return f"<LabelingRun(id={self.id!r}, status={self.status!r})>"


# =============================================================================
# ML Classifier Predictions
# =============================================================================


class ClassifierPrediction(Base):
    """ML classifier predictions for audit trail and analysis.

    Stores predictions from FP (False Positive), EP (ESG Pre-filter), and
    ESG (Multi-label) classifiers. Used to track which articles were filtered
    by ML classifiers vs sent to LLM for labeling.
    """

    __tablename__ = "classifier_predictions"
    __table_args__ = (
        Index("ix_classifier_predictions_article_id", "article_id"),
        Index("ix_classifier_predictions_classifier_type", "classifier_type"),
        Index("ix_classifier_predictions_created_at", "created_at"),
        Index("ix_classifier_predictions_action_taken", "action_taken"),
        Index("ix_classifier_predictions_type_action", "classifier_type", "action_taken"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id = Column(
        UUID(as_uuid=True),
        ForeignKey("articles.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Classifier identification
    classifier_type = Column(String(20), nullable=False)  # 'fp', 'ep', 'esg'
    model_version = Column(String(100))  # registry version string (e.g. 'v2.5.0'), or a value in src.deployment.versioning.NON_VERSION_SENTINELS

    # Prediction result
    probability = Column(Float, nullable=False)  # Raw probability from model (0.0-1.0)
    prediction = Column(Boolean, nullable=False)  # Binary prediction result
    threshold_used = Column(Float, nullable=False)  # Threshold used for this prediction

    # FP-specific fields (nullable for other classifiers)
    # Note: DB column is 'risk_level' for backward compatibility, attribute is 'confidence_level'
    confidence_level = Column("risk_level", String(20))  # 'low', 'medium', 'high' for FP classifier

    # EP/ESG-specific fields (nullable for FP)
    esg_categories = Column(JSON)  # For ESG multi-label predictions

    # Novelty scoring (for drift detection)
    # Computed from sentence-transformer embeddings BEFORE FP classification
    novelty_score = Column(Float)  # 0-1 score, higher = more novel topic
    novelty_cluster = Column(Integer)  # Nearest cluster centroid index

    # Decision tracking
    action_taken = Column(String(50), nullable=False)  # one of FP_ACTIONS for the FP classifier
    skip_reason = Column(String(255))  # Reason for skipping LLM (if applicable)

    # Error handling
    error_message = Column(Text)  # If prediction failed

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationships
    article = relationship("Article", back_populates="classifier_predictions")

    def __repr__(self) -> str:
        return f"<ClassifierPrediction(type={self.classifier_type!r}, action={self.action_taken!r})>"


# =============================================================================
# Scorecard History Models
# =============================================================================


class ScorecardSnapshot(Base):
    """Daily sustainability scorecard snapshot metadata.

    Stores the settings and article counts for each scorecard calculation.
    One row per day per period length (e.g., 14-day rolling window).
    """

    __tablename__ = "scorecard_snapshots"
    __table_args__ = (
        Index("ix_scorecard_snapshots_period_day", "period_days", "period_end", unique=True),
        Index("ix_scorecard_snapshots_period_end", text("period_end DESC")),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    period_days = Column(Integer, nullable=False)
    # DATE, as migrations/006_scorecard_history.sql creates them (D043). create_all does
    # not alter an existing table, so a table it built while these were DateTime keeps
    # timestamp columns until migrated (#267).
    period_start = Column(Date, nullable=False)
    period_end = Column(Date, nullable=False)
    articles_in_period = Column(Integer, nullable=False, default=0)
    articles_after_dedup = Column(Integer, nullable=False, default=0)
    duplicates_removed = Column(Integer, nullable=False, default=0)
    similarity_threshold = Column(Float, nullable=False, default=0.56)
    require_label_match = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationships
    brand_scores = relationship(
        "ScorecardBrandScore", back_populates="snapshot", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<ScorecardSnapshot(period_end={self.period_end!r}, period_days={self.period_days})>"


class ScorecardBrandScore(Base):
    """Per-brand ESG scores for a scorecard snapshot.

    Stores the category-level and total scores for each brand, along with
    ranking information (position, top/bottom performer status, medal).
    """

    __tablename__ = "scorecard_brand_scores"
    __table_args__ = (
        Index("ix_scorecard_brand_scores_snapshot_brand", "snapshot_id", "brand", unique=True),
        Index("ix_scorecard_brand_scores_brand", "brand"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    snapshot_id = Column(
        UUID(as_uuid=True),
        ForeignKey("scorecard_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    brand = Column(String(100), nullable=False)
    environmental = Column(Integer, nullable=False, default=0)
    social = Column(Integer, nullable=False, default=0)
    governance = Column(Integer, nullable=False, default=0)
    digital_transformation = Column(Integer, nullable=False, default=0)
    total = Column(Integer, nullable=False, default=0)
    article_count = Column(Integer, nullable=False, default=0)
    rank_position = Column(Integer, nullable=False)
    is_top_performer = Column(Boolean, nullable=False, default=False)
    is_bottom_performer = Column(Boolean, nullable=False, default=False)
    medal = Column(String(10))  # 'gold', 'silver', 'bronze', or NULL
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationships
    snapshot = relationship("ScorecardSnapshot", back_populates="brand_scores")

    def __repr__(self) -> str:
        return f"<ScorecardBrandScore(brand={self.brand!r}, total={self.total}, rank={self.rank_position})>"
