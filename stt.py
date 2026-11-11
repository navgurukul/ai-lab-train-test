#!/usr/bin/env python3
"""stt.py — Gemini speech-to-text for the train-test app (vendored).

Faithful copy of the battery's transcribe()/ _gemini_curl() (the
battery-proven paid engine). Rules carried over:
  - gemini-3.8-flash is the only trusted model; gemini-3.5-transcribe is
    the backup; gemini-2.5-flash is deliberately excluded (it
    mangle-transcribes this voice).
  - Devanagari prompt for hi/hng wavs (locked rule — Roman-script STT
    confabulates on Hinglish), English prompt for en.
  - curl transport (Python urllib hangs on some machines).
  - Never print stderr — curl failure messages can echo the URL
    containing the key.
  - The key is never printed anywhere; sourced from env
    GOOGLE_API_KEY / GEMINI_API_KEY, else the app's .env.
"""
import base64
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

TRUSTED_STT = ["gemini-3.8-flash"]   # the only model trusted on this voice
BACKUP_STT = ["gemini-3.5-transcribe"]


def load_key() -> str:
    """Key from env, else the app's .env — never printed."""
    env = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if env:
        return env.strip()
    env_file = HERE / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            for prefix in ("GOOGLE_API_KEY=", "GEMINI_API_KEY="):
                if line.startswith(prefix):
                    return line.split("=", 1)[1].strip()
    raise RuntimeError("No STT key found — set GEMINI_API_KEY in the app's "
                       ".env (see .env.example) or a GOOGLE_API_KEY env var")


def _gemini_curl(model: str, key: str, body: dict, timeout: int = 120) -> str:
    """POST via curl. Never print stderr — curl failure messages can echo
    the URL containing the key."""
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           + model + ":generateContent?key=" + key)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as fh:
        json.dump(body, fh)
        tmp = fh.name
    try:
        proc = subprocess.run(
            ["curl", "-s", "-m", str(timeout),
             "-H", "Content-Type: application/json",
             "--data-binary", "@" + tmp, url],
            capture_output=True, text=True, timeout=timeout + 15)
    finally:
        Path(tmp).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"curl exit {proc.returncode}")
    resp = json.loads(proc.stdout or "{}")
    if "candidates" in resp:
        return resp["candidates"][0]["content"]["parts"][0].get("text", "").strip()
    raise RuntimeError("API error: " +
                       str(resp.get("error", {}).get("message", resp))[:200])


def transcribe(path: Path, key: str, deva: bool) -> tuple[str, str]:
    """wav -> (model, text). deva=True = Devanagari prompt (hi/hng)."""
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    prompt = ("Transcribe this audio exactly, word for word, in Devanagari "
              "script. Output only the transcription." if deva else
              "Transcribe this audio exactly, word for word. Output only the "
              "transcription.")
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "audio/wav", "data": b64}},
        ]}],
        "generationConfig": {"temperature": 0.0},
    }
    for models, tries in ((TRUSTED_STT, 3), (BACKUP_STT, 2)):
        for m in models:
            for _ in range(tries):
                try:
                    text = _gemini_curl(m, key, body)
                    if text:
                        return m, text
                except Exception as e:
                    logging.warning("%s -> %s", m, e)
                time.sleep(3)
    return "STT-FLAKE", ""
