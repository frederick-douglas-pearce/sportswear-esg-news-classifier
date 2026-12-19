"""Configuration settings for data collection."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    newsdata_api_key: str = Field(default_factory=lambda: os.getenv("NEWSDATA_API_KEY", ""))
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news"
        )
    )
    max_api_calls_per_day: int = Field(
        default_factory=lambda: int(os.getenv("MAX_API_CALLS_PER_DAY", "200"))
    )
    scrape_delay_seconds: float = Field(
        default_factory=lambda: float(os.getenv("SCRAPE_DELAY_SECONDS", "2"))
    )
    gdelt_timespan: str = Field(
        default_factory=lambda: os.getenv("GDELT_TIMESPAN", "3m")  # 3 months default
    )
    gdelt_max_records: int = Field(
        default_factory=lambda: int(os.getenv("GDELT_MAX_RECORDS", "250"))
    )
    # Largest unzipped GKG file the bulk parser reads; a larger one is refused (#390, D074)
    gkg_max_uncompressed_bytes: int = Field(
        default_factory=lambda: int(os.getenv("GKG_MAX_UNCOMPRESSED_BYTES", str(64 * 1024 * 1024)))
    )
    # The bulk GKG path's run (#392, D076): files one run processes, the age of the newest listed
    # file past which the feed is stale, and how far back a live run catches up
    gkg_max_files_per_run: int = Field(
        default_factory=lambda: int(os.getenv("GKG_MAX_FILES_PER_RUN", "48"))
    )
    gkg_stale_after_minutes: int = Field(
        default_factory=lambda: int(os.getenv("GKG_STALE_AFTER_MINUTES", "90"))
    )
    gkg_catchup_max_days: int = Field(
        default_factory=lambda: int(os.getenv("GKG_CATCHUP_MAX_DAYS", "3"))
    )
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )

    # Deduplication settings for scorecard
    dedup_similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.56"))
    )
    dedup_require_label_match: bool = Field(
        default_factory=lambda: os.getenv("DEDUP_REQUIRE_LABEL_MATCH", "true").lower() == "true"
    )

    model_config = ConfigDict(frozen=True)


BRANDS: list[str] = [
    "Nike",
    "Adidas",
    "Puma",
    "Under Armour",
    "Lululemon",
    "Patagonia",
    "Columbia Sportswear",
    "New Balance",
    "ASICS",
    "Reebok",
    "Skechers",
    "Fila",
    "The North Face",
    "Vans",
    "Converse",
    "Salomon",
    "Mammut",
    "Umbro",
    "Anta",
    "Li-Ning",
    "Brooks Running",
    "Decathlon",
    "Deckers",
    "Yonex",
    "Mizuno",
    "K-Swiss",
    "Altra Running",
    "Hoka",
    "Saucony",
    "Merrell",
    "Timberland",
    "Spyder",
    "On Running",
    "Allbirds",
    "Gymshark",
    "Everlast",
    "Arc'teryx",
    "Jack Wolfskin",
    "Athleta",
    "Vuori",
    "Cotopaxi",
    "Prana",
    "Eddie Bauer",
    "361 Degrees",
    "Xtep",
    "Peak Sport",
    "Mountain Hardwear",
    "Black Diamond",
    "Outdoor Voices",
    "Diadora"
]

# Blocked domains - sources known to produce low-quality or AI-generated content
BLOCKED_DOMAINS: list[str] = [
    "openpr.com",  # AI-generated market reports with no real journalism
    "kicksonfire.com",  # Sneaker product catalog listings, not news articles
]

KEYWORDS: list[str] = [
    # Environmental
    "sustainability",
    "climate",
    "emissions",
    "recycling",
    "environment",
    "carbon",
    "green",
    # Social
    "labor",
    "workers",
    "factory",
    "supply chain",
    "diversity",
    # Governance
    "ESG",
    "ethics",
    "transparency",
    # Digital Transformation
    "digital",
    "technology",
    "innovation"
]

# Max query length for free tier is 100 characters
MAX_QUERY_LENGTH: int = 100

LANGUAGE: str = "en"

settings = Settings()
