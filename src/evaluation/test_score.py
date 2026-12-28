"""Test the scoring code on made-up answers where we know the right score.

Run from the project folder:
    python src/evaluation/test_score.py
"""

from score import Evaluator


def check(name: str, result: float, expected: float) -> None:
    """Stop with an error if the score is not what we calculated by hand."""
    assert abs(result - expected) < 0.001, f"{name}: got {result:.3f}, expected {expected:.3f}"
    print(f"OK  {name}: {result:.3f}")


def main() -> None:
    """Check every score."""
    evaluator = Evaluator()

    # 3 of the 4 answers are right. F1: positive 1, negative 2/3, neutral 2/3
    gold = ["positive", "negative", "negative", "neutral"]
    scores = evaluator.sentiment(gold, ["positive", "negative", "neutral", "neutral"])
    check("Accuracy", scores["Accuracy"], 3 / 4)
    check("Macro-F1", scores["Macro-F1"], (1 + 2 / 3 + 2 / 3) / 3)

    # 3 real names, 2 found, 1 of them right (the other has the wrong type)
    gold = [{("LOC", "بيروت"), ("PER", "فيروز")}, {("LOC", "لبنان")}]
    scores = evaluator.names(gold, [{("LOC", "بيروت"), ("ORG", "فيروز")}, set()])
    check("Precision of names", scores["Precision"], 1 / 2)
    check("Recall of names", scores["Recall"], 1 / 3)
    check("F1 of names", scores["F1"], 0.4)

    # Two cars in the picture. The pipeline finds one car (wrong size) and a dog
    red = {"label": "car", "color": "red", "size": "small", "position": "left"}
    blue = {"label": "car", "color": "blue", "size": "large", "position": "right"}
    found = {"label": "car", "color": "blue", "size": "medium", "position": "right"}
    scores = evaluator.objects({"picture": [red, blue]}, {"picture": [found, {**red, "label": "dog"}]})
    check("Object precision", scores["Object precision"], 1 / 2)
    check("Color accuracy", scores["Color accuracy"], 1)
    check("Size accuracy", scores["Size accuracy"], 0)
    check("Position accuracy", scores["Position accuracy"], 1)

    # 1 of the 4 words is wrong. Commas and vowel marks do not count as mistakes
    scores = evaluator.speech(["الكهرباء مقطوعة في بيروت"], ["الكَهرباء، مقطوعة من بيروت"])
    check("WER", scores["WER"], 1 / 4)

    # A number is right in words and in digits
    gold = ["صرلنا ستين سنة", "بال اربع وعشرين ساعة", "اربعين الف سيارة", "سنة ألف وتسعمية وخمسة وسبعين"]
    scores = evaluator.speech(gold, ["صرلنا 60 سنة", "بالـ ٢٤ ساعة", "40,000 سيارة", "سنة 1975"])
    check("WER with the same numbers", scores["WER"], 0)
    scores = evaluator.speech(["خمسين شخص"], ["15 شخص"])
    check("WER with a wrong number", scores["WER"], 1 / 2)
    print("All the scores are right.")


if __name__ == "__main__":
    main()
