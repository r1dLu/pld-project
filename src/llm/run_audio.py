"""Pipeline B, speech: ask Gemini to write what is said in every clip.

Reads the clips in data/audio/ and saves:
    outputs/llm_transcripts/track_01.txt ...   one text file for each clip
    outputs/llm_transcripts/transcripts.csv    the model and time

Gemini hears only the first 60 seconds of each clip, the same part as Whisper.

To test it, use another recording:
    python src/llm/run_audio.py --audio data/test_audio --output outputs_test

Run from the project folder:
    python src/llm/run_audio.py
"""

import argparse
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

import client
from client import LLMClient

PROMPT_FILE = Path("prompts/audio_prompt.txt")
SECONDS_USED = 60
RETRIES = 5  # how many times we ask again after a bad answer
AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".ogg"}

log = logging.getLogger("run_audio")


def cut(file: Path, folder: str) -> Path:
    """Save the first 60 seconds of a clip in a temporary file, as 16 kHz mono."""
    target = Path(folder) / f"{file.stem}.wav"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-t", str(SECONDS_USED), "-i", str(file),
        "-ac", "1", "-ar", "16000", str(target),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    return target


def check(answer: dict) -> None:
    """Raise an error if the answer has no text."""
    if not answer["text"].strip():
        raise ValueError("The answer has no text.")


def main() -> None:
    """Send every clip to Gemini and save the answers."""
    parser = argparse.ArgumentParser(description="Turn audio clips into text with Gemini.")
    parser.add_argument("--audio", type=Path, default=Path("data/audio"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client.LOG_FILE = args.output / "llm_log.jsonl"  # keeps the tests out of the real log

    files = sorted(file for file in args.audio.glob("*") if file.suffix.lower() in AUDIO_TYPES)
    if not files:
        sys.exit(f"There are no audio files in {args.audio}.")
    folder = args.output / "llm_transcripts"
    folder.mkdir(parents=True, exist_ok=True)
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    llm = LLMClient(retries=RETRIES)

    rows = []
    with tempfile.TemporaryDirectory() as temporary:
        for file in files:
            sound = cut(file, temporary)
            start = time.perf_counter()
            try:
                text = llm.ask(prompt, files=[sound], check=check)["text"].strip()
            except Exception as error:  # one bad answer must not stop the other clips
                log.warning("%s: no valid answer (%s)", file.name, error)
                text = ""
            seconds = round(time.perf_counter() - start, 2)
            (folder / f"{file.stem}.txt").write_text(text, encoding="utf-8")
            log.info("%s: %s seconds of work", file.stem, seconds)
            rows.append({"track_id": file.stem, "model": llm.model, "processing_time_s": seconds})
    pd.DataFrame(rows).to_csv(folder / "transcripts.csv", index=False, encoding="utf-8-sig")
    log.info("Saved %d transcripts in %s", len(rows), folder)


if __name__ == "__main__":
    main()
