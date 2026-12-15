"""Collect primary customer review dataset from Google Play Store.

Gathers real customer reviews across major consumer shopping apps using
`google-play-scraper` with balanced star-rating sampling (1, 2, 4, 5 stars)
and saves raw JSONL/CSV + collection metadata for reproducibility.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from google_play_scraper import Sort, reviews

RAW_DIR = Path("data/raw")
RAW_CSV_PATH = RAW_DIR / "customer_reviews_raw.csv"
META_PATH = RAW_DIR / "collection_metadata.json"

TARGET_APPS = [
    {"app_id": "com.amazon.mShop.android.shopping", "app_name": "Amazon Shopping"},
    {"app_id": "com.ebay.mobile", "app_name": "eBay"},
    {"app_id": "com.walmart.android", "app_name": "Walmart"},
    {"app_id": "com.alibaba.aliexpresshd", "app_name": "AliExpress"},
    {"app_id": "com.einnovation.temu", "app_name": "Temu"},
]

RATINGS_TO_COLLECT = [1, 2, 4, 5]
REVIEWS_PER_RATING_PER_APP = 250  # 5 apps * 4 ratings * 250 = ~5,000 raw reviews


def anonymize_id(raw_id: str) -> str:
    """Hash raw platform review ID for privacy while preserving deduplication."""
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]


def collect_all_reviews() -> None:
    """Fetch reviews per app and rating, then persist raw CSV and metadata."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, object]] = []
    app_stats: list[dict[str, object]] = []

    for app in TARGET_APPS:
        app_id = app["app_id"]
        app_name = app["app_name"]
        app_count = 0

        for rating in RATINGS_TO_COLLECT:
            batch, _ = reviews(
                app_id,
                lang="en",
                country="us",
                sort=Sort.MOST_RELEVANT,
                count=REVIEWS_PER_RATING_PER_APP,
                filter_score_with=rating,
            )
            for item in batch:
                content = (item.get("content") or "").strip()
                if not content:
                    continue
                review_at = item.get("at")
                rows.append(
                    {
                        "review_hash": anonymize_id(str(item.get("reviewId", content))),
                        "app_id": app_id,
                        "app_name": app_name,
                        "rating": int(item.get("score", rating)),
                        "review_text": content.replace("\r\n", " ").replace("\n", " "),
                        "thumbs_up_count": int(item.get("thumbsUpCount") or 0),
                        "review_date": review_at.isoformat() if review_at else "",
                        "collected_at_utc": collected_at,
                    }
                )
                app_count += 1

        app_stats.append({"app_id": app_id, "app_name": app_name, "collected_rows": app_count})
        print(f"Collected {app_count} reviews from {app_name} ({app_id})")

    fieldnames = [
        "review_hash",
        "app_id",
        "app_name",
        "rating",
        "review_text",
        "thumbs_up_count",
        "review_date",
        "collected_at_utc",
    ]
    with RAW_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "source": "Google Play Store (via google-play-scraper)",
        "language": "en",
        "country": "us",
        "sort_order": "MOST_RELEVANT",
        "ratings_sampled": RATINGS_TO_COLLECT,
        "target_per_rating_per_app": REVIEWS_PER_RATING_PER_APP,
        "collected_at_utc": collected_at,
        "total_raw_rows": len(rows),
        "apps": app_stats,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} total raw reviews to {RAW_CSV_PATH}")


if __name__ == "__main__":
    collect_all_reviews()
