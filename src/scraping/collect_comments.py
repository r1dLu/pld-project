"""Step 1b: collect YouTube comments with Apify.

Reads the video links in data/videos.txt, asks Apify for their comments,
hides the usernames and saves everything in data/comments_raw.csv.

Run from the project folder:
    python src/scraping/collect_comments.py
"""

import argparse
import logging
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
from apify_client import ApifyClient
from dotenv import load_dotenv

ACTOR_ID = "lergassy/youtube-comments-scraper"  # the Apify tool we use
VIDEOS_FILE = Path("data/videos.txt")
RAW_FILE = Path("data/comments_raw.csv")
COLUMNS = ["comment_id", "post_id", "user", "date", "likes", "text"]

YOUTUBE_LINK = re.compile(r"^https?://(www\.|m\.)?(youtube\.com/(watch\?|shorts/)|youtu\.be/)")
MENTION = re.compile(r"@[\w.\-]+")

log = logging.getLogger("collect_comments")


def read_video_links(path: Path) -> list[str]:
    """Return the video links in the file, without blank lines, notes or repeats."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    links = [line for line in lines if line and not line.startswith("#")]
    for link in links:
        if not YOUTUBE_LINK.match(link):
            raise ValueError(f"This is not a YouTube video link: {link}")
    if not links:
        raise ValueError(f"No links found. Paste your video links into {path} first.")
    return list(dict.fromkeys(links))


class CommentScraper:
    """Collects YouTube comments through Apify and hides the usernames."""

    def __init__(self, client: ApifyClient, max_cost_usd: float = 1.0) -> None:
        self.client = client
        self.max_cost_usd = max_cost_usd

    def collect(self, links: list[str], per_video: int) -> pd.DataFrame:
        """Ask Apify for the comments and return them as a clean table."""
        run = self.client.actor(ACTOR_ID).call(
            run_input={
                "videoUrls": links,
                "maxCommentsPerVideo": per_video,
                "sort": "top",
                "includeReplies": False,
            },
            max_total_charge_usd=Decimal(str(self.max_cost_usd)),
        )
        if run is None:
            raise RuntimeError("Apify did not start. Check your key and internet connection.")
        if run.status != "SUCCEEDED":
            log.warning("Apify stopped early (status: %s). Keeping what it found.", run.status)
        rows = list(self.client.dataset(run.default_dataset_id).iterate_items())
        return self.to_table(rows)

    @staticmethod
    def to_table(rows: list[dict]) -> pd.DataFrame:
        """Keep only the columns we need and replace usernames with user_001, user_002..."""
        aliases: dict[str, str] = {}
        comments = []
        for row in rows:
            if row.get("rowType") == "error":
                log.warning("Apify could not read a video: %s", row.get("errorMessage"))
            if row.get("rowType") != "comment":
                continue
            author = row.get("authorChannelId") or row.get("authorName") or row["commentId"]
            alias = aliases.setdefault(author, f"user_{len(aliases) + 1:03d}")
            comments.append(
                {
                    "comment_id": row["commentId"],
                    "post_id": row["videoId"],
                    "user": alias,
                    "date": row.get("publishedAt"),
                    "likes": row.get("likes"),
                    "text": MENTION.sub("@user", row.get("text") or ""),
                }
            )
        return pd.DataFrame(comments, columns=COLUMNS)


def main() -> None:
    """Read the settings, collect the comments and save them."""
    parser = argparse.ArgumentParser(description="Collect YouTube comments with Apify.")
    parser.add_argument("--per-video", type=int, default=100, help="comments per video")
    parser.add_argument("--max-cost", type=float, default=1.0, help="spending limit in USD")
    parser.add_argument("--overwrite", action="store_true", help="replace the saved comments")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.per_video < 1:
        sys.exit("--per-video must be 1 or more.")
    if RAW_FILE.exists() and not args.overwrite:
        sys.exit(f"{RAW_FILE} already exists. Add --overwrite to replace it.")
    load_dotenv()
    token = os.getenv("APIFY_TOKEN")
    if not token:
        sys.exit("No Apify key found. Put it in the .env file (see README.md).")
    try:
        links = read_video_links(VIDEOS_FILE)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))

    log.info("Collecting up to %d comments from each of %d videos...", args.per_video, len(links))
    table = CommentScraper(ApifyClient(token), args.max_cost).collect(links, args.per_video)
    if table.empty:
        sys.exit("No comments were found. Check that the videos have comments turned on.")
    table.to_csv(RAW_FILE, index=False, encoding="utf-8-sig")
    log.info("Saved %d comments in %s", len(table), RAW_FILE)


if __name__ == "__main__":
    main()
