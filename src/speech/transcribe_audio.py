"""Pipeline A, speech: turn the audio clips into text with Whisper.

Reads the clips in data/audio/ and saves:
    outputs/transcripts/track_01.txt ...   one text file for each clip
    outputs/transcripts/transcripts.csv    the length, language, model and time

We use only the first 60 seconds of each clip, because our reference
transcripts cover the same 60 seconds.

Do not run it on data/audio/ before the gold set is locked. To test it, use
another recording:
    python src/speech/transcribe_audio.py --audio data/test_audio --output outputs_test

Run from the project folder:
    python src/speech/transcribe_audio.py
"""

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
LANGUAGE = "ar"  # we tell Whisper that the speech is Arabic
SECONDS_USED = 60
SAMPLE_RATE = 16000  # Whisper expects 16,000 sound values per second
AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".ogg"}

log = logging.getLogger("transcribe_audio")


@dataclass
class Transcript:
    """The text of one clip, with the facts we need for the comparison."""

    track_id: str
    text: str
    duration_s: float
    detected_language: str
    model_size: str
    processing_time_s: float


class Transcriber:
    """Runs Whisper on audio clips."""

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        # Use the model in our folder. If it is not there, Whisper downloads it.
        source = str(MODEL_FOLDER) if MODEL_FOLDER.exists() else model_size
        # int8 makes the model smaller, so that it runs on a normal laptop.
        self.model = WhisperModel(source, device="cpu", compute_type="int8")

    def transcribe(self, file: Path) -> Transcript:
        """Listen to one clip and return its text."""
        sound = decode_audio(str(file), sampling_rate=SAMPLE_RATE)
        sound = sound[: SECONDS_USED * SAMPLE_RATE]
        start = time.perf_counter()
        parts, info = self.model.transcribe(sound, language=LANGUAGE, temperature=0)
        # Whisper does the work while we go through the parts, so we do it here.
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
    """Transcribe every clip in the folder and save the results."""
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
        del row["text"]  # the text is in its own file
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "transcripts.csv", index=False, encoding="utf-8-sig")
    log.info("Saved %d transcripts in %s", len(rows), folder)


if __name__ == "__main__":
    main()
