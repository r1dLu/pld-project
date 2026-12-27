"""Step 2: make the sheets that we fill in by hand (the gold set).

Chooses 150 comments at random and writes the same ones, in the same order,
in one sheet for Rida and one for Lynn. Also makes a sheet for the objects in
the 10 images. The files are saved in data/gold/.

Run from the project folder:
    python src/evaluation/make_sheets.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

COMMENTS_FILE = Path("data/comments.csv")
IMAGES_FOLDER = Path("data/images")
GOLD_FOLDER = Path("data/gold")

SEED = 42  # the same seed always chooses the same comments
NUMBER_OF_COMMENTS = 150
ROWS_PER_IMAGE = 12

SENTIMENTS = ["positive", "negative", "neutral"]
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
SIZES = ["small", "medium", "large"]
POSITIONS = ["left", "center", "right"]

# The 80 objects that YOLO knows
OBJECTS = """person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light,
fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear,
zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball,
kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup,
fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut,
cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard,
cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear,
hair drier, toothbrush""".replace("\n", " ").split(", ")

COMMENT_HELP = [
    "Fill in the yellow columns only. Follow the Labelling Rules page in Notion.",
    "sentiment: choose from the list. Every comment needs one.",
    "PER, LOC, ORG: copy each name exactly as it is written. Leave the cell empty if there is none.",
    "Several names of the same type: put | between them.",
    "Do not discuss your labels until both sheets are finished. Do not sort or delete rows.",
]
COMMENT_EXAMPLE = [0, "example", "تقرير ممتاز عن كهرباء لبنان في بيروت وطرابلس", "positive", "", "بيروت | طرابلس", "كهرباء لبنان"]
IMAGE_HELP = [
    "Fill in the yellow columns only. Follow the Labelling Rules page in Notion.",
    "Write one row for each clear object. Two cars are two rows. Leave the rows you do not need empty.",
    "size: small is under 5% of the picture, medium is 5% to 25%, large is over 25%.",
    "position: cut the picture into three equal columns and see where the middle of the object falls.",
]
IMAGE_EXAMPLE = ["example.jpg", "car", "red", "medium", "left"]

log = logging.getLogger("make_sheets")


class SheetMaker:
    """Makes Excel sheets with instructions, an example and lists to choose from."""

    def __init__(self, columns: dict[str, int], to_fill: list[str], right_to_left: list[str]) -> None:
        self.columns = columns  # name of each column and its width
        self.to_fill = to_fill
        self.right_to_left = right_to_left

    def save(self, path: Path, rows: list[list], help_lines: list[str], example: list, lists: dict) -> None:
        """Write the rows in a 'Labels' sheet and the instructions in a 'How to' sheet."""
        book = Workbook()
        labels, how_to = book.active, book.create_sheet("How to")
        labels.title = "Labels"
        self._write_table(labels, 1, rows)
        labels.freeze_panes = "A2"

        for number, line in enumerate(help_lines, start=1):
            how_to.cell(number, 1, line).font = Font(name="Arial", size=11)
        how_to.cell(len(help_lines) + 2, 1, "Example").font = Font(name="Arial", size=11, bold=True)
        self._write_table(how_to, len(help_lines) + 3, [example])

        names = list(self.columns)
        for column, choices in lists.items():
            position = names.index(column) + 1
            letter = labels.cell(1, position).column_letter
            # The choices are kept on their own sheet, because Excel limits the length of a list
            choice_sheet = book.create_sheet(f"{column} list")
            for number, choice in enumerate(choices, start=1):
                choice_sheet.cell(number, 1, choice)
            choice_sheet.sheet_state = "hidden"
            menu = DataValidation("list", f"'{column} list'!$A$1:$A${len(choices)}", allow_blank=True)
            menu.showErrorMessage, menu.error = True, "Please choose from the list."
            menu.add(f"{letter}2:{letter}{len(rows) + 1}")
            labels.add_data_validation(menu)
        book.save(path)
        log.info("Saved %s", path)

    def _write_table(self, sheet: Worksheet, top: int, rows: list[list]) -> None:
        """Write the column names and the rows, starting at the row 'top'."""
        for column, (name, width) in enumerate(self.columns.items(), start=1):
            head = sheet.cell(top, column, name)
            head.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
            head.fill = PatternFill("solid", fgColor="404040")
            sheet.column_dimensions[head.column_letter].width = width
            for number, row in enumerate(rows, start=1):
                cell = sheet.cell(top + number, column, row[column - 1])
                if isinstance(row[column - 1], str):
                    cell.data_type = "s"  # never read a comment as a formula
                cell.font = Font(name="Arial", size=11)
                arabic = name in self.right_to_left
                cell.alignment = Alignment(
                    wrap_text=True, vertical="top",
                    horizontal="right" if arabic else "left", readingOrder=2 if arabic else 1,
                )  # fmt: skip
                if name in self.to_fill:
                    cell.fill = PatternFill("solid", fgColor="FFF9DB")


def make_comment_sheets() -> None:
    """Choose the comments and save the two identical sheets."""
    comments = pd.read_csv(COMMENTS_FILE, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    chosen = comments.sample(NUMBER_OF_COMMENTS, random_state=SEED)
    pairs = zip(chosen["comment_id"], chosen["text"])
    rows = [[number, comment_id, text, "", "", "", ""] for number, (comment_id, text) in enumerate(pairs, start=1)]
    maker = SheetMaker(
        {"number": 9, "comment_id": 14, "text": 80, "sentiment": 13, "PER": 24, "LOC": 24, "ORG": 24},
        to_fill=["sentiment", "PER", "LOC", "ORG"],
        right_to_left=["text", "PER", "LOC", "ORG"],
    )
    for person in ("rida", "lynn"):
        path = GOLD_FOLDER / f"comments_{person}.xlsx"
        maker.save(path, rows, COMMENT_HELP, COMMENT_EXAMPLE, {"sentiment": SENTIMENTS})


def make_image_sheet() -> None:
    """Save a sheet with empty rows for the objects in each image."""
    images = sorted(IMAGES_FOLDER.glob("*.jpg"))
    rows = [[image.name, "", "", "", ""] for image in images for _ in range(ROWS_PER_IMAGE)]
    maker = SheetMaker(
        {"image": 24, "object": 18, "color": 14, "size": 14, "position": 14},
        to_fill=["object", "color", "size", "position"],
        right_to_left=[],
    )
    lists = {"object": OBJECTS, "color": COLORS, "size": SIZES, "position": POSITIONS}
    maker.save(GOLD_FOLDER / "images_rida.xlsx", rows, IMAGE_HELP, IMAGE_EXAMPLE, lists)


def main() -> None:
    """Make every sheet, unless they exist already."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    GOLD_FOLDER.mkdir(parents=True, exist_ok=True)
    existing = sorted(path.name for path in GOLD_FOLDER.glob("*.xlsx"))
    if existing:
        sys.exit(f"These sheets exist already, and running this again would erase your labels: {existing}")
    make_comment_sheets()
    make_image_sheet()


if __name__ == "__main__":
    main()
