"""Pipeline B, images: ask Gemini for three objects in every picture.

Reads the pictures in data/images/ and saves outputs/llm_image_objects.json,
in the same form as the YOLO results, so that the two can be compared.

To test it, use other pictures:
    python src/llm/run_images.py --images data/test_images --output outputs_test

Run from the project folder:
    python src/llm/run_images.py
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import client
from client import LLMClient

sys.path.append(str(Path(__file__).resolve().parents[1] / "vision"))
from objects import DetectedObject, make_class

PROMPT_FILE = Path("prompts/image_prompt.txt")
OBJECTS_PER_IMAGE = 3
RETRIES = 5  # how many times we ask again after a bad answer
COLORS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"}
SIZES = {"small", "medium", "large"}
POSITIONS = {"left", "center", "right"}

log = logging.getLogger("run_images")


def check(answer: dict) -> None:
    """Raise an error if the answer does not follow the rules in the prompt."""
    objects = answer["objects"]
    if len(objects) != OBJECTS_PER_IMAGE:
        raise ValueError(f"Expected {OBJECTS_PER_IMAGE} objects, got {len(objects)}.")
    for item in objects:
        if not item["label"]:
            raise ValueError("An object has no name.")
        if item["color"] not in COLORS or item["size"] not in SIZES or item["position"] not in POSITIONS:
            raise ValueError(f"A value is not on our list: {item}")


def to_objects(answer: dict) -> list[DetectedObject]:
    """Turn the answer into the same Python classes as YOLO.

    Gemini gives no confidence and no box, so these two stay empty.
    """
    return [
        make_class(item["label"])(
            label=item["label"],
            confidence=None,
            bbox=None,
            color=item["color"],
            size=item["size"],
            position=item["position"],
        )
        for item in answer["objects"]
    ]


def main() -> None:
    """Send every picture to Gemini and save the answers."""
    parser = argparse.ArgumentParser(description="Find three objects in every picture with Gemini.")
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client.LOG_FILE = args.output / "llm_log.jsonl"  # keeps the tests out of the real log

    files = sorted(args.images.glob("*.jpg"))
    if not files:
        sys.exit(f"There are no pictures in {args.images}.")
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    llm = LLMClient(retries=RETRIES)

    results = []
    for file in files:
        start = time.perf_counter()
        try:
            objects = to_objects(llm.ask(prompt, files=[file], check=check))
        except Exception as error:  # one bad answer must not stop the other pictures
            log.warning("%s: no valid answer (%s)", file.name, error)
            objects = []
        seconds = round(time.perf_counter() - start, 3)
        for item in objects:
            log.info("%s: %r", file.name, item)
        results.append(
            {
                "image_id": file.stem,
                "processing_time_s": seconds,
                "objects": [item.to_dict() for item in objects],
            }
        )

    target = args.output / "llm_image_objects.json"
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Saved the objects of %d pictures in %s", len(results), target)


if __name__ == "__main__":
    main()
