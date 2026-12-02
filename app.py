#!/usr/bin/env python3
"""
KhabarTez24 Hindi TTS microservice.

Open-source, self-hosted text-to-speech for the kt-audio-news WordPress
plugin. Engine: Piper TTS (MIT) with official hi_IN voices from
rhasspy/piper-voices (Hugging Face).

API
---
GET  /health  -> {"status": "ok", "voices": [...]}
GET  /voices  -> list of available voices (name, gender, language)
POST /tts     -> {"text": str, "voice": str, "speed": float}
                 Header: X-API-Key: <KT_TTS_API_KEY>
                 Returns: audio/mpeg (MP3, mono, 48 kbps)

Long text is split on sentence boundaries (। . ! ? …), synthesised chunk
by chunk, concatenated, and encoded to MP3 with ffmpeg.
"""
import io
import os
import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from piper import PiperVoice
from piper.config import SynthesisConfig

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = Path(os.environ.get("KT_TTS_VOICES_DIR", BASE_DIR / "voices"))
API_KEY = os.environ.get("KT_TTS_API_KEY", "")

# name -> (model filename, gender). Files live in VOICES_DIR.
VOICE_REGISTRY = {
    "hi_IN-priyamvada-medium": ("hi_IN-priyamvada-medium.onnx", "female"),
    "hi_IN-pratham-medium": ("hi_IN-pratham-medium.onnx", "male"),
    "hi_IN-rohan-medium": ("hi_IN-rohan-medium.onnx", "male"),
}
DEFAULT_VOICE = "hi_IN-priyamvada-medium"
MAX_CHARS = 20000          # hard cap per request
CHUNK_CHARS = 600          # sentence-group size per synthesis call

_loaded: dict[str, PiperVoice] = {}
_lock = threading.Lock()

app = FastAPI(title="KhabarTez24 Hindi TTS", version="1.0.0")


def available_voices() -> list[dict]:
    out = []
    for name, (fname, gender) in VOICE_REGISTRY.items():
        if (VOICES_DIR / fname).exists() and (VOICES_DIR / (fname + ".json")).exists():
            out.append({"name": name, "gender": gender, "language": "hi_IN"})
    return out


def get_voice(name: str) -> PiperVoice:
    if name not in _loaded:
        fname = VOICE_REGISTRY[name][0]
        _loaded[name] = PiperVoice.load(
            VOICES_DIR / fname, VOICES_DIR / (fname + ".json")
        )
    return _loaded[name]


def split_chunks(text: str) -> list[str]:
    """Sentence-aware chunking: split on sentence enders, group <= CHUNK_CHARS."""
    parts = [p.strip() for p in re.split(r"(?<=[।.!?…])\s+", text) if p.strip()]
    if not parts:
        parts = [text.strip()]
    chunks, cur = [], ""
    for p in parts:
        if len(p) > CHUNK_CHARS:  # a single over-long sentence: hard-split
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(p), CHUNK_CHARS):
                chunks.append(p[i : i + CHUNK_CHARS])
            continue
        if len(cur) + len(p) + 1 <= CHUNK_CHARS:
            cur = (cur + " " + p).strip()
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str = DEFAULT_VOICE
    speed: float = Field(1.0, ge=0.5, le=2.0)


@app.get("/health")
def health():
    return {"status": "ok", "engine": "piper", "voices": available_voices()}


@app.get("/voices")
def voices():
    return {"voices": available_voices(), "default": DEFAULT_VOICE}


@app.post("/tts")
def tts(req: TTSRequest, x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    if req.voice not in VOICE_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown voice: {req.voice}")
    if not (VOICES_DIR / VOICE_REGISTRY[req.voice][0]).exists():
        raise HTTPException(status_code=400, detail=f"Voice not installed: {req.voice}")
    text = re.sub(r"\s+", " ", req.text).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=400, detail=f"Text too long (max {MAX_CHARS} chars)")

    # Piper length_scale: >1 = slower, <1 = faster. speed 1.25 -> 0.8.
    syn = SynthesisConfig(length_scale=round(1.0 / req.speed, 3))
    chunks = split_chunks(text)

    with _lock:  # onnx sessions are not thread-safe; serialise synthesis
        voice = get_voice(req.voice)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            first = True
            for chunk in chunks:
                tmp = io.BytesIO()
                with wave.open(tmp, "wb") as twf:
                    voice.synthesize_wav(chunk, twf, syn_config=syn)
                tmp.seek(0)
                with wave.open(tmp, "rb") as twf:
                    if first:
                        wf.setparams(twf.getparams())
                        first = False
                    wf.writeframes(twf.readframes(twf.getnframes()))
        wav_bytes = buf.getvalue()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        wav_path = f.name
    mp3_path = wav_path + ".mp3"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
             "-codec:a", "libmp3lame", "-b:a", "48k", "-ac", "1", mp3_path],
            check=True, timeout=300,
        )
        mp3 = Path(mp3_path).read_bytes()
    finally:
        for p in (wav_path, mp3_path):
            try:
                os.unlink(p)
            except OSError:
                pass
    return Response(content=mp3, media_type="audio/mpeg")


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)[:300]})
