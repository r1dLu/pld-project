"""Pipeline A, images: find three objects in every picture with YOLO.

Reads the pictures in data/images/ and saves:
    outputs/image_objects.json   the three objects of each picture
    outputs/image_run.json       the model version, settings and time
    outputs/annotated/           the pictures with the boxes drawn on them

Do not run it on data/images/ before the gold set is locked. To test it, use
other pictures:
    python src/vision/detect_objects.py --images data/test_images --output outputs_test

Run from the project folder:
    python src/vision/detect_objects.py
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import ultralytics
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from objects import DetectedObject, get_color, get_position, get_size, make_class

MODEL_FILE = "models/yolo26m.pt"
OBJECTS_PER_IMAGE = 3
MIN_CONFIDENCE = 0.25  # ignore boxes that YOLO is less sure about
PICTURE_TYPES = {".jpg", ".jpeg", ".png"}

log = logging.getLogger("detect_objects")


class ObjectDetector:
    """Runs YOLO on pictures and turns its answers into our Python classes."""

    def __init__(self, model_file: str) -> None:
        self.model_file = model_file
        Path(model_file).parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(model_file)  # downloaded the first time
        # The first picture is always slower, so we use an empty one to warm up.
        self.model.predict(Image.new("RGB", (640, 640)), verbose=False)

    def detect(self, picture: Image.Image) -> list[DetectedObject]:
        """Return the three objects that YOLO is most sure about."""
        result = self.model.predict(picture, conf=MIN_CONFIDENCE, verbose=False)[0]
        found = []
        for box in result.boxes:
            label = result.names[int(box.cls)]
            corners = tuple(round(number) for number in box.xyxy[0].tolist())
            found.append(
                make_class(label)(
                    label=label,
                    confidence=round(float(box.conf), 3),
                    bbox=corners,
                    color=get_color(picture, corners),
                    size=get_size(corners, picture.width, picture.height),
                    position=get_position(corners, picture.width),
                )
            )
        found.sort(key=lambda item: item.confidence, reverse=True)
        return found[:OBJECTS_PER_IMAGE]


def draw(picture: Image.Image, objects: list[DetectedObject], target: Path) -> None:
    """Save a copy of the picture with a box and a name for each object."""
    copy = picture.copy()
    pen = ImageDraw.Draw(copy)
    line = max(2, picture.width // 300)
    font = ImageFont.load_default(size=max(14, picture.width // 45))
    for item in objects:
        left, top, right, bottom = item.bbox
        text = f"{item.label}: {item.color}, {item.size}, {item.position}"
        pen.rectangle(item.bbox, outline="red", width=line)
        place = pen.textbbox((left, top), text, font=font)
        pen.rectangle(place, fill="red")
        pen.text((left, top), text, fill="white", font=font)
    copy.save(target)


def main() -> None:
    """Run YOLO on every picture in the folder and save the results."""
    parser = argparse.ArgumentParser(description="Find three objects in every picture.")
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    files = sorted(file for file in args.images.glob("*") if file.suffix.lower() in PICTURE_TYPES)
    if not files:
        sys.exit(f"There are no pictures in {args.images}.")
    (args.output / "annotated").mkdir(parents=True, exist_ok=True)

    detector = ObjectDetector(MODEL_FILE)
    results = []
    for file in files:
        picture = Image.open(file).convert("RGB")
        start = time.perf_counter()
        objects = detector.detect(picture)
        seconds = round(time.perf_counter() - start, 3)
        if len(objects) < OBJECTS_PER_IMAGE:
            log.warning("%s: found only %d objects", file.name, len(objects))
        for item in objects:
            log.info("%s: %r", file.name, item)
        draw(picture, objects, args.output / "annotated" / file.name)
        results.append(
            {
                "image_id": file.stem,
                "processing_time_s": seconds,
                "objects": [item.to_dict() for item in objects],
            }
        )

    run = {
        "model": Path(MODEL_FILE).stem,
        "ultralytics_version": ultralytics.__version__,
        "min_confidence": MIN_CONFIDENCE,
        "images": len(results),
        "total_time_s": round(sum(item["processing_time_s"] for item in results), 3),
    }
    for name, content in (("image_objects.json", results), ("image_run.json", run)):
        text = json.dumps(content, ensure_ascii=False, indent=2)
        (args.output / name).write_text(text, encoding="utf-8")
    log.info("Saved the objects of %d pictures in %s", len(results), args.output)


if __name__ == "__main__":
    main()
