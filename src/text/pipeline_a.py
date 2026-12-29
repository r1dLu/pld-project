"""Pipeline A: sentiment and names for every clean comment (run from the project folder).

Test on made-up comments:               python src/text/pipeline_a.py --test
Run only after the gold set is locked:  python src/text/pipeline_a.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save the chart to a file, no window
import matplotlib.pyplot as plt
import torch
from huggingface_hub import hf_hub_download
from transformers import (AutoConfig, AutoModelForSequenceClassification,
                          AutoModelForTokenClassification, AutoTokenizer, pipeline)

SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"  # dialect Arabic
NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
INPUT = Path("data/comments.csv")
OUT = Path("outputs")
CONVERTED = Path.home() / ".cache" / "pld_models"  # not uploaded to GitHub
MADE_UP = [
    {"comment_id": "test1", "text": "لبنان حلو كتير"},
    {"comment_id": "test2", "text": "الوضع بالمطار سيء جدا"},
    {"comment_id": "test3", "text": "سافر سامي من بيروت الى دبي"},
]


MODEL_CLASSES = {
    "text-classification": AutoModelForSequenceClassification,
    "token-classification": AutoModelForTokenClassification,
}


def load(task, name, **options):
    # These models are saved in PyTorch's old file format, which new versions
    # refuse to open by default. So we convert each one once to the new format,
    # outside the project folder. weights_only=False can run code hidden in a
    # file, so use it only for a trusted source (here: CAMeL Lab).
    folder = CONVERTED / name.split("/")[-1]
    if not (folder / "pytorch_model.bin").exists():
        path = hf_hub_download(name, "pytorch_model.bin")
        weights = torch.load(path, map_location="cpu", weights_only=False)
        AutoConfig.from_pretrained(name).save_pretrained(folder)
        torch.save(weights, folder / "pytorch_model.bin")
    model = MODEL_CLASSES[task].from_pretrained(folder)
    # Both models read at most 512 tokens, so longer comments are cut.
    tokenizer = AutoTokenizer.from_pretrained(name, model_max_length=512)
    return pipeline(task, model=model, tokenizer=tokenizer, **options)


def clean_entities(found):
    """Rename PERS to PER and drop MISC and anything else."""
    result = []
    for item in found:
        kind = item["entity_group"].replace("PERS", "PER")
        if kind in ("PER", "LOC", "ORG"):
            result.append({"type": kind, "name": item["word"]})
    return result


def main():
    out = OUT
    if "--test" in sys.argv:  # made-up comments, saved in a separate folder
        comments, out = MADE_UP, OUT / "test"
    else:
        with INPUT.open(encoding="utf-8-sig", newline="") as f:
            comments = list(csv.DictReader(f))
    sentiment = load("text-classification", SENTIMENT_MODEL)
    ner = load("token-classification", NER_MODEL, aggregation_strategy="first")

    rows, sentiments = [], Counter()
    names = {"PER": Counter(), "LOC": Counter(), "ORG": Counter()}
    for number, comment in enumerate(comments, 1):
        text = comment["text"]
        label = sentiment(text, truncation=True)[0]
        entities = clean_entities(ner(text))
        sentiments[label["label"]] += 1
        for entity in entities:
            names[entity["type"]][entity["name"]] += 1
        rows.append({
            "comment_id": comment["comment_id"],
            "text": text,
            "sentiment": label["label"],
            "sentiment_score": round(label["score"], 4),
            "entities": json.dumps(entities, ensure_ascii=False),
        })
        if number % 50 == 0:
            print(f"{number}/{len(comments)} comments done")

    out.mkdir(parents=True, exist_ok=True)
    with (out / "text_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    order = ["positive", "negative", "neutral"]
    plt.bar(order, [sentiments[s] for s in order])
    plt.title("Comment sentiment (Pipeline A)")
    plt.ylabel("Number of comments")
    plt.savefig(out / "sentiment_chart.png", dpi=150)

    lines = []
    for kind, counter in names.items():
        lines.append(f"Top 10 {kind}")
        lines += [f"  {name}: {count}" for name, count in counter.most_common(10)]
    (out / "top_names.txt").write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"Saved {len(rows)} rows, the chart and the names list in {out}")


if __name__ == "__main__":
    main()
