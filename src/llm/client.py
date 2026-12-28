"""LLMClient: sends a prompt to Gemini and returns the answer as JSON."""

import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

LOG_FILE = Path("outputs/llm_log.jsonl")  # every answer is saved here


class LLMClient:
    def __init__(self, model=None, retries=30):
        load_dotenv()
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise SystemExit("No GEMINI_API_KEY found in the .env file.")
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.retries = retries

    def ask(self, prompt, files=(), check=None):
        """Send the prompt (and optional image/audio files) and return JSON.

        files: list of paths, for images and audio.
        check: a function that raises an error if the answer is incomplete.
        """
        parts = [prompt]
        for path in files:
            path = Path(path)
            kind = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                    ".mp3": "audio/mp3", ".wav": "audio/wav"}[path.suffix.lower()]
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=kind))

        for attempt in range(1, self.retries + 1):
            start = time.time()
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=parts,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
                )
                self._save(prompt, files, response, time.time() - start)
                answer = json.loads(response.text)  # fails if the JSON is not valid
                if check:
                    check(answer)
                return answer
            except Exception as error:
                print(f"Attempt {attempt} failed: {error}")
                if attempt == self.retries:
                    raise
                time.sleep(60 if "429" in str(error) else 60)  # 429 = too many requests

    def _save(self, prompt, files, response, seconds):
        usage = response.usage_metadata
        record = {
            "model": self.model,
            "prompt_id": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
            "files": [str(f) for f in files],
            "answer": response.text,
            "seconds": round(seconds, 2),
            "input_tokens": usage.prompt_token_count,
            "output_tokens": usage.candidates_token_count,
            "total_tokens": usage.total_token_count,
        }
        LOG_FILE.parent.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
