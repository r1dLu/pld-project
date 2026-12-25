"""Step 1a: find videos on our topic and download their pictures.

Searches YouTube through Apify with the searches in data/searches.txt.
Saves the list of videos in data/videos_found.csv and each video's picture
in data/image_candidates/, so we can choose the best 10 by hand.

Run from the project folder:
    python src/scraping/find_videos.py
"""

import argparse
import logging
import os
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import requests
from apify_client import ApifyClient
from dotenv import load_dotenv

ACTOR_ID = "streamers/youtube-scraper"  # the Apify tool we use
SEARCHES_FILE = Path("data/searches.txt")
VIDEOS_FILE = Path("data/videos_found.csv")
PICTURES_FOLDER = Path("data/image_candidates")

log = logging.getLogger("find_videos")


def read_lines(path: Path) -> list[str]:
    """Return the lines of a text file, without blank lines and notes."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


class VideoFinder:
    """Finds YouTube videos through Apify and downloads their pictures."""

    def __init__(self, client: ApifyClient, max_cost_usd: float = 1.0) -> None:
        self.client = client
        self.max_cost_usd = max_cost_usd

    def search(self, searches: list[str], per_search: int) -> pd.DataFrame:
        """Return the videos found, with the most commented first."""
        run = self.client.actor(ACTOR_ID).call(
            run_input={
                "searchQueries": searches,
                "maxResults": per_search,
                "maxResultsShorts": 0,
                "maxResultStreams": 0,
            },
            max_total_charge_usd=Decimal(str(self.max_cost_usd)),
        )
        if run is None:
            raise RuntimeError("Apify did not start. Check your key and internet connection.")
        if run.status != "SUCCEEDED":
            log.warning("Apify stopped early (status: %s). Keeping what it found.", run.status)
        videos = [
            {
                "video_id": row["id"],
                "title": row.get("title"),
                "channel": row.get("channelName"),
                "duration": row.get("duration"),
                "comments": row.get("commentsCount") or 0,
                "url": row.get("url"),
                "picture_url": row.get("thumbnailUrl"),
            }
            for row in self.client.dataset(run.default_dataset_id).iterate_items()
            if row.get("id")
        ]
        columns = ["video_id", "title", "channel", "duration", "comments", "url", "picture_url"]
        table = pd.DataFrame(videos, columns=columns).drop_duplicates("video_id")
        return table.sort_values("comments", ascending=False).reset_index(drop=True)

    @staticmethod
    def download_pictures(videos: pd.DataFrame, folder: Path) -> int:
        """Save every video's picture as <video_id>.jpg and return how many worked."""
        folder.mkdir(parents=True, exist_ok=True)
        saved = 0
        for video in videos.itertuples():
            if not isinstance(video.picture_url, str):
                continue
            try:
                answer = requests.get(video.picture_url, timeout=30)
                answer.raise_for_status()
            except requests.RequestException as error:
                log.warning("Could not download the picture of %s: %s", video.video_id, error)
                continue
            (folder / f"{video.video_id}.jpg").write_bytes(answer.content)
            saved += 1
        return saved


def main() -> None:
    """Read the settings, find the videos and save the results."""
    parser = argparse.ArgumentParser(description="Find YouTube videos with Apify.")
    parser.add_argument("--per-search", type=int, default=20, help="videos per search")
    parser.add_argument("--max-cost", type=float, default=1.0, help="spending limit in USD")
    parser.add_argument("--overwrite", action="store_true", help="replace the saved list")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.per_search < 1:
        sys.exit("--per-search must be 1 or more.")
    if VIDEOS_FILE.exists() and not args.overwrite:
        sys.exit(f"{VIDEOS_FILE} already exists. Add --overwrite to replace it.")
    load_dotenv()
    token = os.getenv("APIFY_TOKEN")
    if not token:
        sys.exit("No Apify key found. Put it in the .env file (see README.md).")
    searches = read_lines(SEARCHES_FILE)
    if not searches:
        sys.exit(f"Write at least one search in {SEARCHES_FILE} first.")

    finder = VideoFinder(ApifyClient(token), args.max_cost)
    videos = finder.search(searches, args.per_search)
    if videos.empty:
        sys.exit("No videos were found. Try different searches.")
    videos.to_csv(VIDEOS_FILE, index=False, encoding="utf-8-sig")
    log.info("Saved %d videos in %s", len(videos), VIDEOS_FILE)
    saved = finder.download_pictures(videos, PICTURES_FOLDER)
    log.info("Saved %d pictures in %s", saved, PICTURES_FOLDER)


if __name__ == "__main__":
    main()
