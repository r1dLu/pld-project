"""Step 1d: save the audio clips we chose.

Reads data/audio_clips.txt (video link, start time, end time), downloads the
sound of each video, cuts out the part we want and saves it as
data/audio/track_01.mp3, track_02.mp3 and so on (16 kHz, one channel).

Run from the project folder:
    python src/scraping/collect_audio.py
"""

import logging
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio_ffmpeg
import pandas as pd
import yt_dlp

from collect_comments import YOUTUBE_LINK
from find_videos import read_lines

CLIPS_FILE = Path("data/audio_clips.txt")
AUDIO_FOLDER = Path("data/audio")
LIST_FILE = Path("data/audio_tracks.csv")
SHORTEST, LONGEST = 30, 300  # seconds, from the project brief

log = logging.getLogger("collect_audio")


def to_seconds(time: str) -> int:
    """Turn '1:30' into 90."""
    minutes, seconds = time.split(":")
    if int(seconds) > 59:
        raise ValueError(time)
    return int(minutes) * 60 + int(seconds)


@dataclass
class Clip:
    """One audio clip: which video it comes from and which part we want."""

    track_id: str
    url: str
    start_s: int
    end_s: int

    @property
    def duration_s(self) -> int:
        """Length of the clip in seconds."""
        return self.end_s - self.start_s

    @classmethod
    def from_line(cls, number: int, line: str) -> "Clip":
        """Read a clip from one line of data/audio_clips.txt."""
        try:
            url, start, end = line.split()
            clip = cls(f"track_{number:02d}", url, to_seconds(start), to_seconds(end))
        except ValueError:
            raise ValueError(f"Write this line as: link 0:30 2:00\n  {line}") from None
        if not YOUTUBE_LINK.match(url):
            raise ValueError(f"This is not a YouTube video link: {url}")
        if not SHORTEST <= clip.duration_s <= LONGEST:
            raise ValueError(f"{clip.track_id} must last between 30 seconds and 5 minutes.")
        return clip


class AudioCollector:
    """Downloads the sound of YouTube videos and cuts out clips."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)

    def collect(self, clip: Clip) -> Path:
        """Download one clip and return where it was saved."""
        with tempfile.TemporaryDirectory() as temporary:
            options = {
                "format": "bestaudio/best",
                "outtmpl": f"{temporary}/sound.%(ext)s",
                "noplaylist": True,
                "quiet": True,
            }
            with yt_dlp.YoutubeDL(options) as downloader:
                downloader.download([clip.url])
            sound = next(Path(temporary).glob("sound.*"))
            return self.cut(sound, clip)

    def cut(self, sound: Path, clip: Clip) -> Path:
        """Keep only the chosen part, as 16 kHz mono, which Whisper expects."""
        target = self.folder / f"{clip.track_id}.mp3"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-ss", str(clip.start_s), "-t", str(clip.duration_s), "-i", str(sound),
            "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(target),
        ]  # fmt: skip
        subprocess.run(command, check=True)
        return target


def main() -> None:
    """Read the list of clips, save each one and write a summary table."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        lines = read_lines(CLIPS_FILE)
        clips = [Clip.from_line(number, line) for number, line in enumerate(lines, start=1)]
    except ValueError as error:
        sys.exit(str(error))
    if not clips:
        sys.exit(f"Write your clips in {CLIPS_FILE} first.")

    collector = AudioCollector(AUDIO_FOLDER)
    saved = []
    for clip in clips:
        try:
            path = collector.collect(clip)
        except (yt_dlp.utils.DownloadError, subprocess.CalledProcessError) as error:
            log.warning("Could not save %s: %s", clip.track_id, error)
            continue
        log.info("Saved %s (%d seconds)", path, clip.duration_s)
        saved.append({**asdict(clip), "duration_s": clip.duration_s})
    pd.DataFrame(saved).to_csv(LIST_FILE, index=False, encoding="utf-8-sig")
    log.info("Saved %d of %d clips", len(saved), len(clips))


if __name__ == "__main__":
    main()
