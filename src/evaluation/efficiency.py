"""Time, cost and failed answers of both pipelines. Used by score.py.

Pipeline A runs on our own laptops, so it costs nothing. For Pipeline B, every
answer of Gemini is in outputs/llm_log.jsonl, with its time and its tokens.
"""

import json
from pathlib import Path

import pandas as pd

OUTPUTS = Path("outputs")
COMMENTS = 895

# Price of gemini-3.5-flash-lite in USD for one million tokens (December 2026)
INPUT_PRICE = 0.30
OUTPUT_PRICE = 2.50


def read_json(name: str) -> list | dict:
    """Open a JSON file from the outputs folder."""
    return json.loads((OUTPUTS / name).read_text(encoding="utf-8"))


def read_log() -> list[dict]:
    """Open the log of Gemini. Every line is one answer."""
    lines = (OUTPUTS / "llm_log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def average(numbers: list[float]) -> float:
    """Add the numbers and divide by how many there are."""
    return sum(numbers) / len(numbers)


def image_time(name: str) -> float:
    """Average time for one image."""
    return average([image["processing_time_s"] for image in read_json(name)])


def clip_time(folder: str) -> float:
    """Average time for one clip."""
    table = pd.read_csv(OUTPUTS / folder / "transcripts.csv", encoding="utf-8-sig")
    return average(table["processing_time_s"].tolist())


def cost(answers: list[dict]) -> float:
    """Price of all the answers, from the number of tokens."""
    tokens_in = sum(answer["input_tokens"] for answer in answers)
    tokens_out = sum(answer["output_tokens"] for answer in answers)
    return (tokens_in * INPUT_PRICE + tokens_out * OUTPUT_PRICE) / 1_000_000


def failed_answers(answers: list[dict]) -> float:
    """Share of the answers that were not valid, in percent.

    After an answer that is not valid, our code asks the same question again.
    So a question that is in the log twice means one failed answer.
    """
    questions = {(answer["prompt_id"], str(answer["files"])) for answer in answers}
    return 100 * (len(answers) - len(questions)) / len(answers)


def failed_items() -> float:
    """Share of the comments, images and clips without any answer in Pipeline A, in percent."""
    comments = pd.read_csv(OUTPUTS / "text_results.csv", encoding="utf-8-sig", keep_default_na=False)
    images = read_json("image_objects.json")
    clips = list((OUTPUTS / "transcripts").glob("track_*.txt"))
    failed = COMMENTS - (comments["sentiment"] != "").sum()
    failed += sum(not image["objects"] for image in images)
    failed += sum(not clip.read_text(encoding="utf-8-sig").strip() for clip in clips)
    return 100 * failed / (COMMENTS + len(images) + len(clips))


def score_efficiency() -> dict:
    """Return the time per item, the cost and the failed answers of both pipelines."""
    answers = read_log()
    text_answers = [answer for answer in answers if not answer["files"]]
    # The running time of CAMeLBERT, in the same form as image_run.json. Empty until we have it
    comment_time = None
    if (OUTPUTS / "text_run.json").exists():
        comment_time = read_json("text_run.json")["total_time_s"] / COMMENTS
    a = {
        "Seconds per comment": comment_time,
        "Seconds per image": image_time("image_objects.json"),
        "Seconds per clip": clip_time("transcripts"),
        "Total cost (USD)": 0.0,
        "Failed answers (%)": failed_items(),
    }
    b = {
        "Seconds per comment": sum(answer["seconds"] for answer in text_answers) / COMMENTS,
        "Seconds per image": image_time("llm_image_objects.json"),
        "Seconds per clip": clip_time("llm_transcripts"),
        "Total cost (USD)": cost(answers),
        "Failed answers (%)": failed_answers(answers),
    }
    return {
        "A": {("Efficiency", name): value for name, value in a.items()},
        "B": {("Efficiency", name): value for name, value in b.items()},
    }
