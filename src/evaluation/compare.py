"""List comments where Pipeline A and Pipeline B disagree (run from the project folder)."""
import csv
import json
import random

A_FILE = "outputs/text_results.csv"
B_FILE = "outputs/llm_text_results.csv"
OUT_FILE = "outputs/disagreements.csv"
TYPES = {"PER": "PER", "PERS": "PER", "PERSON": "PER", "LOC": "LOC",
         "LOCATION": "LOC", "ORG": "ORG", "ORGANIZATION": "ORG"}


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["comment_id"]: row for row in csv.DictReader(f)}


def names(cell):
    """Turn the entities column into a set of (type, name) pairs."""
    result = set()
    for item in json.loads(cell or "[]"):
        kind = item.get("type") or item.get("label") or item.get("entity_type")
        name = item.get("name") or item.get("text") or item.get("word")
        if kind is None or name is None:
            raise SystemExit(f"Unknown entity format: {item}")
        kind = TYPES.get(kind.upper())
        if kind:
            result.add((kind, name.strip()))
    return result


def show(pairs):
    return " | ".join(f"{kind}: {name}" for kind, name in sorted(pairs)) or "-"


a, b = read(A_FILE), read(B_FILE)
sentiment, entity = [], []
for cid in a:
    if cid not in b:
        continue
    text = a[cid]["text"]
    one, two = a[cid]["sentiment"].lower(), b[cid]["sentiment"].lower()
    if one != two:
        sentiment.append(["sentiment", cid, text, one, two, "", ""])
    one, two = names(a[cid]["entities"]), names(b[cid]["entities"])
    if one != two:
        entity.append(["names", cid, text, show(one), show(two), "", ""])

print(f"Compared {len(set(a) & set(b))} comments")
print(f"Sentiment disagreements: {len(sentiment)}")
print(f"Name disagreements: {len(entity)}")

random.seed(1)  # the same random sample every time
with open(OUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["kind", "comment_id", "text", "pipeline_A", "pipeline_B",
                     "who_is_right", "why"])
    for rows in (sentiment, entity):
        writer.writerows(random.sample(rows, min(30, len(rows))))
print(f"Saved a sample of up to 30 of each in {OUT_FILE}")
