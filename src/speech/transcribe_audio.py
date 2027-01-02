import argparse
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import faster_whisper
import pandas as pd
from faster_whisper import WhisperModel, decode_audio

MODEL_SIZE = "large-v3-turbo"
MODEL_FOLDER = Path("models") / f"whisper-{MODEL_SIZE}"
LANGUAGE = "ar"
SECONDS_USED = 60
SAMPLE_RATE = 16000
AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".ogg"}

log = logging.getLogger("transcribe_audio")


@dataclass
class Transcript:
    track_id: str
    text: str
    duration_s: float
    detected_language: str
    model_size: str
    processing_time_s: float


class Transcriber:
    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        source = str(MODEL_FOLDER) if MODEL_FOLDER.exists() else model_size
        self.model = WhisperModel(source, device="cpu", compute_type="int8")

    def transcribe(self, file: Path) -> Transcript:
        sound = decode_audio(str(file), sampling_rate=SAMPLE_RATE)
        sound = sound[: SECONDS_USED * SAMPLE_RATE]
        start = time.perf_counter()
        parts, info = self.model.transcribe(sound, language=LANGUAGE, temperature=0)
        text = "\n".join(part.text.strip() for part in parts)
        seconds = time.perf_counter() - start
        return Transcript(
            track_id=file.stem,
            text=text,
            duration_s=round(len(sound) / SAMPLE_RATE, 1),
            detected_language=info.language,
            model_size=self.model_size,
            processing_time_s=round(seconds, 2),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn audio clips into text.")
    parser.add_argument("--audio", type=Path, default=Path("data/audio"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    files = sorted(file for file in args.audio.glob("*") if file.suffix.lower() in AUDIO_TYPES)
    if not files:
        sys.exit(f"There are no audio files in {args.audio}.")
    folder = args.output / "transcripts"
    folder.mkdir(parents=True, exist_ok=True)

    transcriber = Transcriber(MODEL_SIZE)
    log.info("Whisper %s, faster-whisper %s", MODEL_SIZE, faster_whisper.__version__)
    rows = []
    for file in files:
        result = transcriber.transcribe(file)
        (folder / f"{result.track_id}.txt").write_text(result.text, encoding="utf-8")
        log.info("%s: %s seconds of work", result.track_id, result.processing_time_s)
        row = asdict(result)
        del row["text"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "transcripts.csv", index=False, encoding="utf-8-sig")
    log.info("Saved %d transcripts in %s", len(rows), folder)


if __name__ == "__main__":
    main()
