"""Step 5: score both pipelines against our answer key.

Pipeline A is the specialised models, Pipeline B is the LLM. Results that are
not on GitHub yet are skipped, so the script can be run at any time.

Saves:
    outputs/tables/comparison.csv      all the scores
    outputs/figures/sentiment.png      which sentiments each pipeline mixes up
    outputs/figures/comparison.png     the main scores next to each other

The time, the cost and the failed answers come from efficiency.py.

Run from the project folder:
    python src/evaluation/score.py
"""

import json
import logging
import re
import sys
from pathlib import Path

import jiwer
import matplotlib

matplotlib.use("Agg")  # save the charts as files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.append(str(Path(__file__).resolve().parents[1] / "scraping"))
from arabic_numbers import numbers_to_digits
from clean_comments import CommentCleaner
from efficiency import score_efficiency

GOLD = Path("data/gold")
OUTPUTS = Path("outputs")
SENTIMENTS = ["positive", "negative", "neutral"]
NAME_TYPES = ["PER", "LOC", "ORG"]
ATTACHED = "وفبلك"  # letters that Arabic joins to the next word, as in بلبنان
ATTRIBUTES = ["color", "size", "position"]
PIPELINES = ["A", "B"]
LOWER_IS_BETTER = ["WER", "CER", "Seconds per comment", "Seconds per image", "Seconds per clip",
                   "Total cost (USD)", "Failed answers (%)"]

# Where each pipeline saves its results
TEXT_FILES = {"A": OUTPUTS / "text_results.csv", "B": OUTPUTS / "llm_text_results.csv"}
IMAGE_FILES = {"A": OUTPUTS / "image_objects.json", "B": OUTPUTS / "llm_image_objects.json"}
SPEECH_FOLDERS = {"A": OUTPUTS / "transcripts", "B": OUTPUTS / "llm_transcripts"}

log = logging.getLogger("score")


def clean_name(name: str) -> str:
    """Write a name in one standard way, so that إيران and ايران count as the same."""
    return CommentCleaner.normalise(name)


def without_attached_letters(name: str, real_names: set) -> str:
    """Turn بلبنان into لبنان, but only if لبنان is one of the real names of the comment."""
    shorter = name
    for _ in range(2):  # at most two letters, as in وبلبنان
        if shorter[:1] not in ATTACHED:
            break
        if shorter.startswith("لل") and "ال" + shorter[2:] in real_names:  # للعراق is العراق
            return "ال" + shorter[2:]
        shorter = shorter[1:]
        if shorter in real_names:
            return shorter
    return name


def clean_speech(text: str) -> str:
    """Keep only the spoken words, with every number written in digits."""
    text = CommentCleaner.normalise(text.replace("[غير واضح]", " "))
    text = numbers_to_digits(re.sub(r"[^\w\s,٬]", " ", text))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


class Evaluator:
    """Compares the answers of a pipeline with the answer key."""

    def sentiment(self, gold: list[str], predicted: list[str]) -> dict[str, float]:
        """Accuracy: the share of right answers. Macro-F1: every sentiment counts the same."""
        return {
            "Accuracy": accuracy_score(gold, predicted),
            "Macro-F1": f1_score(gold, predicted, labels=SENTIMENTS, average="macro", zero_division=0),
        }

    def names(self, gold: list[set], predicted: list[set]) -> dict[str, float]:
        """Compare the names of each comment. A name is right if its text and type are right."""
        right = sum(len(g & p) for g, p in zip(gold, predicted))
        found = sum(len(p) for p in predicted)
        real = sum(len(g) for g in gold)
        precision = right / found if found else 0.0
        recall = right / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if right else 0.0
        return {"Precision": precision, "Recall": recall, "F1": f1}

    def names_without_attached(self, gold: list[set], predicted: list[set]) -> dict[str, float]:
        """The same scores, but بلبنان also counts as right when the real name is لبنان."""
        fixed = []
        for g, p in zip(gold, predicted):
            real = {t: {name for kind, name in g if kind == t} for t in NAME_TYPES}
            fixed.append({(t, name if name in real[t] else without_attached_letters(name, real[t])) for t, name in p})
        return self.names(gold, fixed)

    def match_objects(self, gold: list[dict], predicted: list[dict]) -> list[tuple[dict, dict]]:
        """Pair each predicted object with a gold object of the same name, each used only once.

        If a picture has several objects with the same name, the pair with the
        most equal attributes is chosen first.
        """
        pairs = [
            (sum(g[a] == p[a] for a in ATTRIBUTES), i, j)
            for i, g in enumerate(gold)
            for j, p in enumerate(predicted)
            if g["label"] == p["label"]
        ]
        used_gold, used_predicted, matches = set(), set(), []
        for _, i, j in sorted(pairs, key=lambda pair: -pair[0]):
            if i not in used_gold and j not in used_predicted:
                used_gold.add(i)
                used_predicted.add(j)
                matches.append((gold[i], predicted[j]))
        return matches

    def objects(self, gold: dict[str, list], predicted: dict[str, list]) -> dict[str, float]:
        """Precision: the share of predicted objects that are really there.

        The attributes are checked only for the objects that were named correctly.
        """
        matches = []
        for image, objects in gold.items():
            matches += self.match_objects(objects, predicted.get(image, []))
        total = sum(len(objects) for objects in predicted.values())
        scores = {"Object precision": len(matches) / total if total else 0.0}
        for name in ATTRIBUTES:
            right = sum(g[name] == p[name] for g, p in matches)
            scores[f"{name.capitalize()} accuracy"] = right / len(matches) if matches else 0.0
        return scores

    def speech(self, gold: list[str], predicted: list[str]) -> dict[str, float]:
        """WER: the share of wrong words. CER: the share of wrong letters. Lower is better."""
        gold, predicted = [clean_speech(t) for t in gold], [clean_speech(t) for t in predicted]
        return {"WER": jiwer.wer(gold, predicted), "CER": jiwer.cer(gold, predicted)}


def split_gold_names(row: pd.Series) -> set:
    """Turn the PER, LOC and ORG cells of the answer key into a set of (type, name)."""
    return {(t, clean_name(n)) for t in NAME_TYPES for n in row[t].split("|") if n.strip()}


def read_predicted_names(cell: str) -> set:
    """Turn the JSON list of a pipeline into a set of (type, name).

    Gemini's file calls the name "text", and CAMeLBERT's file calls it "name".
    """
    return {(e["type"], clean_name(e.get("text") or e["name"])) for e in json.loads(cell or "[]") if e["type"] in NAME_TYPES}


def score_text(evaluator: Evaluator) -> tuple[dict, dict]:
    """Score sentiment and names. Also return the confusion matrices for the chart."""
    gold = pd.read_csv(GOLD / "comments_final.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    scores, matrices = {}, {}
    for pipeline, path in TEXT_FILES.items():
        if not path.exists():
            log.info("Pipeline %s, text: %s is not there yet", pipeline, path)
            continue
        results = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        both = gold.merge(results, on="comment_id", suffixes=("_gold", "_predicted"))
        if len(both) != len(gold):
            sys.exit(f"{path} must contain each of the {len(gold)} labelled comments once.")
        right, answer = both["sentiment_gold"].tolist(), both["sentiment_predicted"].tolist()
        gold_names = [split_gold_names(row) for _, row in both.iterrows()]
        found_names = [read_predicted_names(cell) for cell in both["entities"]]
        scores[pipeline] = {
            **{("Sentiment", k): v for k, v in evaluator.sentiment(right, answer).items()},
            **{("NER", k): v for k, v in evaluator.names(gold_names, found_names).items()},
            ("NER", "F1 without attached letters"): evaluator.names_without_attached(gold_names, found_names)["F1"],
        }
        matrices[pipeline] = confusion_matrix(right, answer, labels=SENTIMENTS)
    return scores, matrices


def score_images(evaluator: Evaluator) -> dict:
    """Score the objects and their attributes."""
    sheet = pd.read_excel(GOLD / "images_rida.xlsx", sheet_name="Labels", dtype=str, keep_default_na=False)
    sheet = sheet[sheet["object"] != ""].rename(columns={"object": "label"})
    gold = {Path(image).stem: rows.to_dict("records") for image, rows in sheet.groupby("image")}
    scores = {}
    for pipeline, path in IMAGE_FILES.items():
        if not path.exists():
            log.info("Pipeline %s, images: %s is not there yet", pipeline, path)
            continue
        results = json.loads(path.read_text(encoding="utf-8"))
        predicted = {item["image_id"]: item["objects"] for item in results}
        scores[pipeline] = {("Objects", k): v for k, v in evaluator.objects(gold, predicted).items()}
    return scores


def score_speech(evaluator: Evaluator) -> dict:
    """Score the transcripts."""
    files = sorted((GOLD / "transcripts").glob("track_*.txt"))
    gold = [file.read_text(encoding="utf-8-sig") for file in files]
    scores = {}
    for pipeline, folder in SPEECH_FOLDERS.items():
        missing = [file.name for file in files if not (folder / file.name).exists()]
        if missing:
            log.info("Pipeline %s, speech: %s is missing %s", pipeline, folder, missing)
            continue
        predicted = [(folder / file.name).read_text(encoding="utf-8-sig") for file in files]
        scores[pipeline] = {("Speech", k): v for k, v in evaluator.speech(gold, predicted).items()}
    return scores


def make_table(*parts: dict) -> pd.DataFrame:
    """Put all the scores in one table and say which pipeline is better."""
    columns = {p: {k: v for part in parts for k, v in part.get(p, {}).items()} for p in PIPELINES}
    order = list(dict.fromkeys(key for part in parts for p in PIPELINES for key in part.get(p, {})))
    rows = []
    for key in order:
        a, b = columns["A"].get(key), columns["B"].get(key)
        better = ""
        if a is not None and b is not None:
            lower_is_better = key[1] in LOWER_IS_BETTER
            better = "Equal" if round(a, 3) == round(b, 3) else "A" if (a < b) == lower_is_better else "B"
        rows.append({"Task": key[0], "Metric": key[1], "A": a, "B": b, "Better": better})
    return pd.DataFrame(rows, columns=["Task", "Metric", "A", "B", "Better"])


def draw_sentiment(matrices: dict, path: Path) -> None:
    """Draw one table per pipeline: the right sentiment against the answer."""
    figure, charts = plt.subplots(1, len(matrices), figsize=(4.6 * len(matrices), 4.2), squeeze=False)
    for chart, (pipeline, matrix) in zip(charts[0], matrices.items()):
        chart.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
        for i in range(3):
            for j in range(3):
                dark = matrix[i, j] > matrix.sum(axis=1).max() / 2
                chart.text(j, i, matrix[i, j], ha="center", va="center", color="white" if dark else "black")
        chart.set_xticks(range(3), SENTIMENTS)
        chart.set_yticks(range(3), SENTIMENTS)
        chart.set_xlabel("Answer of the pipeline")
        chart.set_ylabel("Gold label")
        chart.set_title(f"Pipeline {pipeline}")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def draw_comparison(table: pd.DataFrame, path: Path) -> None:
    """Draw the scores of both pipelines next to each other."""
    figure, chart = plt.subplots(figsize=(9, 0.5 * len(table) + 1.5))
    places = range(len(table))
    for shift, pipeline, color in ((-0.2, "A", "#2a78d6"), (0.2, "B", "#eb6834")):
        values = table[pipeline].astype(float)
        bars = chart.barh([p + shift for p in places], values.fillna(0), height=0.36, color=color, label=f"Pipeline {pipeline}")
        chart.bar_label(bars, ["" if pd.isna(v) else f"{v:.2f}" for v in values], padding=3, fontsize=8)
    names = [f"{t}: {m}" + (" (lower is better)" if m in LOWER_IS_BETTER else "") for t, m in zip(table["Task"], table["Metric"])]
    chart.set_yticks(places, names)
    chart.invert_yaxis()
    chart.set_xlim(0, max(1.1, table[PIPELINES].astype(float).max().max() * 1.1))
    chart.spines[["top", "right"]].set_visible(False)
    chart.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    """Score everything that is ready and save the table and the charts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not (GOLD / "comments_final.csv").exists():
        sys.exit("Make the answer key first: python src/evaluation/settle_labels.py")
    evaluator = Evaluator()
    text, matrices = score_text(evaluator)
    table = make_table(text, score_images(evaluator), score_speech(evaluator), score_efficiency())
    if table.empty:
        sys.exit("There are no results to score yet.")

    for folder in ("tables", "figures"):
        (OUTPUTS / folder).mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUTPUTS / "tables" / "comparison.csv", index=False, encoding="utf-8-sig")
    if matrices:
        draw_sentiment(matrices, OUTPUTS / "figures" / "sentiment.png")
    draw_comparison(table[table["Task"] != "Efficiency"], OUTPUTS / "figures" / "comparison.png")
    print(table.round(3).fillna("-").to_string(index=False))


if __name__ == "__main__":
    main()
