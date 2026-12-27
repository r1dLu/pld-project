"""Step 3: compare the two comment sheets and make the final answer key.

Run it twice, from the project folder:
    python src/evaluation/settle_labels.py

The first time, it finds where Rida and Lynn differ, prints how much they agree
(Cohen's kappa) and makes two sheets for Batoul in data/gold/. When she has
filled them in, the second run saves the answer key in
data/gold/comments_final.csv.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from make_sheets import GOLD_FOLDER, SENTIMENTS, SheetMaker

RIDA_FILE = GOLD_FOLDER / "comments_rida.xlsx"
LYNN_FILE = GOLD_FOLDER / "comments_lynn.xlsx"
SENTIMENT_FILE = GOLD_FOLDER / "settle_sentiment.xlsx"
NAMES_FILE = GOLD_FOLDER / "settle_names.xlsx"
FINAL_FILE = GOLD_FOLDER / "comments_final.csv"

NAME_TYPES = ["PER", "LOC", "ORG"]
NO_NAMES = "-"  # Batoul writes this when the comment has no name of that type

SENTIMENT_HELP = [
    "Fill in the yellow column only. Follow the Labelling Rules page in Notion.",
    "label_1 and label_2 are the two different answers. In 'final', choose the right one.",
    "Read the comment first. You may choose the third option if both answers are wrong.",
]
NAMES_HELP = [
    "Fill in the yellow column only. Follow the Labelling Rules page in Notion.",
    "label_1 and label_2 are the two different answers. In 'final', write the right names.",
    "Copy each name exactly as it is written in the comment. Put | between several names.",
    "Write each name once, even if the comment repeats it.",
    f"If there is no name of that type, write {NO_NAMES}",
]

log = logging.getLogger("settle_labels")


def read_sheet(path: Path) -> pd.DataFrame:
    """Read an Excel sheet as text, keeping empty cells empty."""
    return pd.read_excel(path, sheet_name="Labels", dtype=str, keep_default_na=False)


def split_names(cell: str) -> list[str]:
    """Turn 'بيروت | طرابلس' into a list of names, each one only once."""
    names = [name.strip() for name in cell.split("|")]
    return list(dict.fromkeys(name for name in names if name and name != NO_NAMES))


def find_differences(rida: pd.DataFrame, lynn: pd.DataFrame) -> tuple[list[list], list[list]]:
    """Return the rows where the sentiments differ, and the rows where the names differ."""
    sentiments, names = [], []
    for first, second in zip(rida.to_dict("records"), lynn.to_dict("records")):
        start = [int(first["number"]), first["text"]]
        if first["sentiment"] != second["sentiment"]:
            sentiments.append([*start, first["sentiment"], second["sentiment"], ""])
        for kind in NAME_TYPES:
            if set(split_names(first[kind])) != set(split_names(second[kind])):
                names.append([*start, kind, first[kind], second[kind], ""])
    return sentiments, names


def make_settling_sheets(rida: pd.DataFrame, lynn: pd.DataFrame) -> None:
    """Print the agreement and save the two sheets for Batoul."""
    sentiments, names = find_differences(rida, lynn)
    kappa = cohen_kappa_score(rida["sentiment"], lynn["sentiment"])
    log.info("Same sentiment in %d of %d comments", len(rida) - len(sentiments), len(rida))
    log.info("Cohen's kappa for sentiment: %.3f", kappa)
    log.info("To settle: %d sentiments and %d names", len(sentiments), len(names))

    columns = {"number": 9, "text": 80, "label_1": 13, "label_2": 13, "final": 13}
    example = [0, "برافو، ساعة كهرباء باليوم", "positive", "negative", "negative"]
    maker = SheetMaker(columns, to_fill=["final"], right_to_left=["text"])
    maker.save(SENTIMENT_FILE, sentiments, SENTIMENT_HELP, example, {"final": SENTIMENTS})

    columns = {"number": 9, "text": 80, "type": 9, "label_1": 28, "label_2": 28, "final": 28}
    example = [0, "الكهرباء مقطوعة في بيروت وطرابلس", "LOC", "بيروت", "بيروت | طرابلس", "بيروت | طرابلس"]
    maker = SheetMaker(columns, to_fill=["final"], right_to_left=["text", "label_1", "label_2", "final"])
    maker.save(NAMES_FILE, names, NAMES_HELP, example, {})


def make_answer_key(rida: pd.DataFrame) -> None:
    """Put the agreed labels and Batoul's decisions together, and save the answer key."""
    sentiments, names = read_sheet(SENTIMENT_FILE), read_sheet(NAMES_FILE)
    final = rida.set_index("number").copy()
    problems = []

    for row in sentiments.itertuples():
        if row.final not in SENTIMENTS:
            problems.append(f"{SENTIMENT_FILE.name}, comment {row.number}: choose a sentiment")
        final.loc[row.number, "sentiment"] = row.final
    for row in names.itertuples():
        if not row.final.strip():
            problems.append(f"{NAMES_FILE.name}, comment {row.number}, {row.type}: empty, write the names or {NO_NAMES}")
        final.loc[row.number, row.type] = row.final

    for kind in NAME_TYPES:
        final[kind] = final[kind].map(split_names)
        for number, row in final.iterrows():
            wrong = [name for name in row[kind] if name not in row["text"]]
            if wrong:
                problems.append(f"comment {number}, {kind}: not written like this in the comment: {wrong}")
        final[kind] = final[kind].map(" | ".join)
    if problems:
        sys.exit("The answer key is not ready yet:\n  " + "\n  ".join(problems))
    final.reset_index().to_csv(FINAL_FILE, index=False, encoding="utf-8-sig")
    log.info("Saved the answer key with %d comments in %s", len(final), FINAL_FILE)


def main() -> None:
    """Make the sheets for Batoul, or the answer key if she has finished."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rida, lynn = read_sheet(RIDA_FILE), read_sheet(LYNN_FILE)
    if list(rida["comment_id"]) != list(lynn["comment_id"]):
        sys.exit("The two sheets do not have the same comments in the same order.")
    if SENTIMENT_FILE.exists() and NAMES_FILE.exists():
        make_answer_key(rida)
    else:
        make_settling_sheets(rida, lynn)


if __name__ == "__main__":
    main()
