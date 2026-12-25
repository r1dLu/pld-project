"""Step 1c: clean the collected comments.

Reads data/comments_raw.csv, removes the comments we cannot use and saves
the rest in data/comments.csv. It is free to run as often as you like.

Run from the project folder:
    python src/scraping/clean_comments.py
"""

import logging
import re
import sys
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data/comments_raw.csv")
CLEAN_FILE = Path("data/comments.csv")
MINIMUM = 500  # required by the project brief

LINK = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")  # vowel marks and tatweel
HIDDEN_MARKS = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
STRETCHED = re.compile(r"(\D)\1{2,}")  # the same character three or more times, except digits
SPACES = re.compile(r"\s+")

log = logging.getLogger("clean_comments")


class CommentCleaner:
    """Removes unusable comments and makes Arabic spelling consistent."""

    @staticmethod
    def remove_links(text: str) -> str:
        """Delete web links and extra spaces."""
        return SPACES.sub(" ", LINK.sub(" ", text)).strip()

    @staticmethod
    def has_words(text: str) -> bool:
        """Return False for comments with only emojis, numbers, symbols or mentions."""
        return any(char.isalpha() for char in text.replace("@user", ""))

    @staticmethod
    def normalise(text: str) -> str:
        """Write Arabic letters in one standard way, so the same word always matches."""
        text = HIDDEN_MARKS.sub("", DIACRITICS.sub("", text))
        text = re.sub(r"[أإآٱ]", "ا", text).replace("ى", "ي")
        text = STRETCHED.sub(r"\1\1", text)
        return SPACES.sub(" ", text).strip().lower()

    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Return only the usable comments, and log how many were removed and why."""
        table = raw.copy()
        table["text"] = table["text"].fillna("").astype(str).map(self.remove_links)

        empty = table["text"] == ""
        log.info("Removed %d empty comments", empty.sum())
        table = table[~empty]

        no_words = ~table["text"].map(self.has_words).astype(bool)
        log.info("Removed %d comments without words", no_words.sum())
        table = table[~no_words].copy()

        table["text_normalised"] = table["text"].map(self.normalise)
        repeated = table.duplicated("comment_id") | table.duplicated("text_normalised")
        log.info("Removed %d duplicates", repeated.sum())
        return table[~repeated].reset_index(drop=True)


def main() -> None:
    """Clean the saved comments and check that enough are left."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not RAW_FILE.exists():
        sys.exit("Run collect_comments.py first.")
    raw = pd.read_csv(RAW_FILE, encoding="utf-8-sig", dtype={"text": str}, keep_default_na=False)
    clean = CommentCleaner().clean(raw)
    clean.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig")
    log.info("Started with %d comments, saved %d in %s", len(raw), len(clean), CLEAN_FILE)
    if len(clean) < MINIMUM:
        log.warning("We need %d. Add more videos and collect again.", MINIMUM)


if __name__ == "__main__":
    main()
