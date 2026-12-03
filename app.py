#!/usr/bin/env python3
"""
KhabarTez24 Hindi TTS microservice.

Open-source, self-hosted text-to-speech for the kt-audio-news WordPress
plugin.

Engines
-------
PRIMARY: Microsoft Edge TTS (python package ``edge-tts``) — free,
neural, far more natural than Piper. Voices:
  - hi-IN-SwaraNeural   (female, DEFAULT)
  - hi-IN-MadhurNeural  (male)
FALLBACK: Piper TTS (MIT) with official hi_IN voices from
rhasspy/piper-voices (Hugging Face). Used automatically when an Edge
synthesis fails, and directly when a Piper voice name is requested.
THIRD ENGINE: Kokoro-82M via ``kokoro-onnx`` (Apache-2.0 code AND
weights — commercial-safe open source). Hindi voices hf_alpha /
hf_beta (female) and hm_omega / hm_psi (male), phonemised with the
espeak-ng ``hi`` G2P bundled in the ``espeakng-loader`` pip package.
Kokoro voices route to Kokoro only (Piper same-gender fallback if the
model fails to load/synthesise). The model is LAZY-LOADED on the first
Kokoro request — see the memory note at ``get_kokoro()``.

API
---
GET  /health  -> {"status": "ok", "engine": "edge-tts", ...voices}
GET  /voices  -> list of available voices (name, gender, language, engine)
POST /tts     -> {"text": str, "voice": str, "speed": float, "lang": str}
                 Header: X-API-Key: <KT_TTS_API_KEY>
                 Returns: audio/mpeg (MP3, mono, 48 kbps)
                 "lang" is the article language ("hi" default). When
                 lang=en and the requested voice is a Hindi voice, the
                 service substitutes the same-gender English Edge voice
                 (en-IN-NeerjaNeural / en-IN-PrabhatNeural) so an
                 English article is never read in a Hindi voice.

Long text is split on sentence boundaries (। . ! ? …), synthesised chunk
by chunk and concatenated, so full-length articles are spoken in full —
there is no per-request content truncation below MAX_CHARS.
"""
import asyncio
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
from starlette.concurrency import run_in_threadpool

from piper import PiperVoice
from piper.config import SynthesisConfig

import edge_tts

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = Path(os.environ.get("KT_TTS_VOICES_DIR", BASE_DIR / "voices"))
API_KEY = os.environ.get("KT_TTS_API_KEY", "")
# Optional outbound proxy for the Edge TTS websocket (only needed on
# networks that force one; unset on Render).
EDGE_PROXY = os.environ.get("KT_TTS_EDGE_PROXY", "") or None

# ---------------------------------------------------------------------------
# Voice registries
# ---------------------------------------------------------------------------
# Edge TTS voices: name -> gender. No local files needed.
EDGE_VOICES = {
    "hi-IN-SwaraNeural": "female",
    "hi-IN-MadhurNeural": "male",
}
# English Edge TTS voices (used only when a request carries lang=en —
# see the language guard in tts()). Same-gender substitutes for the
# Hindi voices above.
EDGE_VOICES_EN = {
    "en-IN-NeerjaNeural": "female",
    "en-IN-PrabhatNeural": "male",
}
# Piper voices: name -> (model filename, gender). Files live in VOICES_DIR.
PIPER_VOICES = {
    "hi_IN-priyamvada-medium": ("hi_IN-priyamvada-medium.onnx", "female"),
    "hi_IN-pratham-medium": ("hi_IN-pratham-medium.onnx", "male"),
    "hi_IN-rohan-medium": ("hi_IN-rohan-medium.onnx", "male"),
}
# When an Edge voice fails, fall back to the same-gender Piper voice.
EDGE_TO_PIPER = {
    "hi-IN-SwaraNeural": "hi_IN-priyamvada-medium",
    "hi-IN-MadhurNeural": "hi_IN-pratham-medium",
}
# Kokoro-82M voices (kokoro-onnx, Apache-2.0): name -> gender.
KOKORO_VOICES = {
    "hf_alpha": "female",
    "hf_beta": "female",
    "hm_omega": "male",
    "hm_psi": "male",
}
# Friendly plugin-facing aliases -> Kokoro voice ids.
KOKORO_ALIASES = {
    "kokoro-female": "hf_alpha",
    "kokoro-male": "hm_omega",
}
# Kokoro failure -> same-gender Piper fallback.
KOKORO_TO_PIPER = {
    "hf_alpha": "hi_IN-priyamvada-medium",
    "hf_beta": "hi_IN-priyamvada-medium",
    "hm_omega": "hi_IN-pratham-medium",
    "hm_psi": "hi_IN-pratham-medium",
}
KOKORO_DIR = Path(os.environ.get("KT_TTS_KOKORO_DIR", BASE_DIR / "kokoro"))
KOKORO_MODEL_FILE = "kokoro-v1.0.int8.onnx"   # ~92 MB, downloaded at build
KOKORO_VOICES_FILE = "voices-v1.0.bin"        # ~28 MB, downloaded at build
KOKORO_CHUNK_CHARS = 200  # espeak languages truncate at 510 phonemes
DEFAULT_VOICE = "hi-IN-SwaraNeural"
PRIMARY_ENGINE = "edge-tts"
FALLBACK_ENGINE = "piper"

MAX_CHARS = 20000          # hard cap per request
CHUNK_CHARS = 600          # sentence-group size per synthesis call
EDGE_CHUNK_TIMEOUT = 120   # seconds per Edge chunk
EDGE_ATTEMPTS = 2          # attempts per Edge chunk before Piper fallback

_loaded: dict[str, PiperVoice] = {}
_lock = threading.Lock()

app = FastAPI(title="KhabarTez24 Hindi TTS", version="2.2.0")


def piper_available() -> list[dict]:
    out = []
    for name, (fname, gender) in PIPER_VOICES.items():
        if (VOICES_DIR / fname).exists() and (VOICES_DIR / (fname + ".json")).exists():
            out.append({"name": name, "gender": gender, "language": "hi_IN", "engine": "piper"})
    return out


def kokoro_available() -> list[dict]:
    if (KOKORO_DIR / KOKORO_MODEL_FILE).exists() and (KOKORO_DIR / KOKORO_VOICES_FILE).exists():
        return [
            {"name": name, "gender": gender, "language": "hi", "engine": "kokoro"}
            for name, gender in KOKORO_VOICES.items()
        ]
    return []


def available_voices() -> list[dict]:
    out = [
        {"name": name, "gender": gender, "language": "hi-IN", "engine": "edge"}
        for name, gender in EDGE_VOICES.items()
    ]
    out.extend(
        {"name": name, "gender": gender, "language": "en-IN", "engine": "edge"}
        for name, gender in EDGE_VOICES_EN.items()
    )
    out.extend(kokoro_available())
    out.extend(piper_available())
    return out


def get_piper_voice(name: str) -> PiperVoice:
    if name not in _loaded:
        fname = PIPER_VOICES[name][0]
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


# ---------------------------------------------------------------------------
# Hindi number normalisation (Kokoro path)
# Every Hindi engine garbles raw numerals, so the Kokoro path first spells
# out ₹ amounts, percentages and bare numbers as Hindi words, then chunks
# by sentence at <= KOKORO_CHUNK_CHARS (espeak-phonemised languages are
# truncated by Kokoro at 510 phonemes — chunking is mandatory).
# ---------------------------------------------------------------------------
_ONES = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह",
    "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस",
    "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "इकतीस", "बत्तीस",
    "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस",
    "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास", "इक्यावन", "बावन",
    "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ", "साठ",
    "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ",
    "उनहत्तर", "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर",
    "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी", "अस्सी",
    "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी",
    "अट्ठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे",
    "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]


def _under_crore(n: int) -> str:
    parts = []
    if n >= 100000:
        parts.append(_ONES[n // 100000] + " लाख")
        n %= 100000
    if n >= 1000:
        parts.append(_ONES[n // 1000] + " हज़ार")
        n %= 1000
    if n >= 100:
        parts.append(_ONES[n // 100] + " सौ")
        n %= 100
    if n > 0 or not parts:
        parts.append(_ONES[n])
    return " ".join(parts)


def _number_to_hindi(n: int) -> str:
    if n < 0:
        return "माइनस " + _number_to_hindi(-n)
    if n >= 10000000:
        s = _under_crore(n // 10000000) + " करोड़"
        if n % 10000000:
            s += " " + _under_crore(n % 10000000)
        return s
    return _under_crore(n)


def _num_token_to_words(tok: str) -> str:
    tok = tok.replace(",", "")
    if "." in tok:
        intpart, _, frac = tok.partition(".")
        base = _number_to_hindi(int(intpart)) if intpart else "शून्य"
        return base + " दशमलव " + " ".join(_ONES[int(d)] for d in frac if d.isdigit())
    if len(tok) > 9:  # phone/account-like strings: spell digit by digit
        return " ".join(_ONES[int(d)] for d in tok if d.isdigit())
    return _number_to_hindi(int(tok))


def normalise_hindi_text(text: str) -> str:
    """Spell out ₹ amounts, percentages and bare numbers as Hindi words."""
    text = re.sub(
        r"₹\s*([\d][\d,]*\.?\d*)",
        lambda m: _num_token_to_words(m.group(1)) + " रुपये",
        text,
    )
    text = re.sub(
        r"([\d][\d,]*\.?\d*)\s*%",
        lambda m: _num_token_to_words(m.group(1)) + " प्रतिशत",
        text,
    )
    text = re.sub(
        r"(?<![\w.])(\d[\d,]*\.?\d*)(?![\w])",
        lambda m: _num_token_to_words(m.group(1)),
        text,
    )
    return text


def kokoro_chunks(text: str, max_chars: int = KOKORO_CHUNK_CHARS) -> list[str]:
    """Sentence-group chunks of at most max_chars (hard-split long ones)."""
    parts = [p.strip() for p in re.split(r"(?<=[।.!?…])\s+|\n+", text) if p.strip()]
    if not parts:
        parts = [text.strip()]
    chunks, cur = [], ""
    for s in parts:
        if len(s) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            rest = s
            while len(rest) > max_chars:
                cut = rest.rfind(" ", 0, max_chars)
                if cut <= 0:
                    cut = max_chars
                chunks.append(rest[:cut].strip())
                rest = rest[cut:].strip()
            cur = rest
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Engine implementations
# ---------------------------------------------------------------------------
async def _edge_chunk(text: str, voice: str, rate: str) -> bytes:
    """Synthesise one chunk with Edge TTS, return MP3 bytes."""
    communicate = edge_tts.Communicate(text, voice, rate=rate, proxy=EDGE_PROXY)
    buf = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    if not buf:
        raise RuntimeError("Edge TTS returned no audio")
    return bytes(buf)


async def edge_synthesize(text: str, voice: str, speed: float) -> bytes:
    """Full text via Edge TTS: chunk, synthesise each, concatenate MP3s."""
    pct = int(round((speed - 1.0) * 100))
    rate = f"{pct:+d}%"
    parts = []
    for chunk in split_chunks(text):
        last_exc: Exception | None = None
        for _ in range(EDGE_ATTEMPTS):
            try:
                parts.append(
                    await asyncio.wait_for(
                        _edge_chunk(chunk, voice, rate), timeout=EDGE_CHUNK_TIMEOUT
                    )
                )
                last_exc = None
                break
            except Exception as exc:  # network hiccup, throttling, timeout…
                last_exc = exc
        if last_exc is not None:
            raise last_exc
    return b"".join(parts)


def piper_synthesize(text: str, voice_name: str, speed: float) -> bytes:
    """Full text via Piper (blocking; run in a threadpool). Returns MP3 bytes."""
    # Piper length_scale: >1 = slower, <1 = faster. speed 1.25 -> 0.8.
    syn = SynthesisConfig(length_scale=round(1.0 / speed, 3))
    chunks = split_chunks(text)

    with _lock:  # onnx sessions are not thread-safe; serialise synthesis
        voice = get_piper_voice(voice_name)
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
        return Path(mp3_path).read_bytes()
    finally:
        for p in (wav_path, mp3_path):
            try:
                os.unlink(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Kokoro engine (lazy-loaded singleton)
# ---------------------------------------------------------------------------
_kokoro = None
_kokoro_lock = threading.Lock()
_kokoro_error: Exception | None = None


def get_kokoro():
    """Load Kokoro-82M (int8 ONNX) on FIRST Kokoro request only.
    MEMORY NOTE: the int8 model was measured at ~392 MB resident on its
    own (independent benchmark) and this whole process peaked at ~638 MB
    RSS during a local end-to-end synthesis test (Python + onnxruntime +
    phonemizer + model). Loading it at boot — or alongside an already
    loaded Piper voice — would blow the 512 MB Render free-tier ceiling
    immediately, so it loads lazily, exactly once, and stays resident.
    Even lazy, a Kokoro request on the 512 MB free plan carries real
    OOM risk; see DEPLOY-BRIEF.md.
    """
    global _kokoro, _kokoro_error
    if _kokoro is not None:
        return _kokoro
    if _kokoro_error is not None:
        raise _kokoro_error
    with _kokoro_lock:
        if _kokoro is None:
            try:
                from kokoro_onnx import Kokoro

                _kokoro = Kokoro(
                    str(KOKORO_DIR / KOKORO_MODEL_FILE),
                    str(KOKORO_DIR / KOKORO_VOICES_FILE),
                )
            except Exception as exc:  # missing files/package -> cache it
                _kokoro_error = exc
                raise
    return _kokoro


def kokoro_synthesize(text: str, voice_name: str, speed: float) -> bytes:
    """Full text via Kokoro (blocking; run in a threadpool). Returns MP3.

    Same production recipe as the local proof: normalise numbers/dates/
    ₹ amounts to Hindi words, split into <=200-char sentence chunks
    (510-phoneme truncation guard), synthesise per chunk, concatenate.
    """
    import numpy as np

    chunks = kokoro_chunks(normalise_hindi_text(text))
    kokoro = get_kokoro()
    pieces = []
    with _lock:  # onnx sessions are not thread-safe; serialise synthesis
        for chunk in chunks:
            samples, _sr = kokoro.create(
                chunk, voice=voice_name, speed=speed, lang="hi"
            )
            pieces.append(np.asarray(samples, dtype=np.float32))
    if not pieces:
        raise RuntimeError("Kokoro returned no audio")
    audio = np.concatenate(pieces)

    # float32 [-1, 1] -> 16-bit PCM WAV (24 kHz mono), then ffmpeg -> MP3,
    # mirroring the Piper path.
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm.tobytes())

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(buf.getvalue())
        wav_path = f.name
    mp3_path = wav_path + ".mp3"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
             "-codec:a", "libmp3lame", "-b:a", "48k", "-ac", "1", mp3_path],
            check=True, timeout=300,
        )
        return Path(mp3_path).read_bytes()
    finally:
        for p in (wav_path, mp3_path):
            try:
                os.unlink(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str = DEFAULT_VOICE
    speed: float = Field(1.0, ge=0.5, le=2.0)
    # Article language ("hi" unless the caller says otherwise). Only
    # used to keep the voice's language matched to the text's language.
    lang: str = "hi"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": PRIMARY_ENGINE,
        "fallback_engine": FALLBACK_ENGINE,
        "default": DEFAULT_VOICE,
        "voices": available_voices(),
    }


@app.get("/voices")
def voices():
    return {
        "voices": available_voices(),
        "default": DEFAULT_VOICE,
        "engine": PRIMARY_ENGINE,
        "fallback_engine": FALLBACK_ENGINE,
    }


@app.post("/tts")
async def tts(req: TTSRequest, x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    text = re.sub(r"\s+", " ", req.text).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=400, detail=f"Text too long (max {MAX_CHARS} chars)")

    # Language guard: the voice must match the article's language. An
    # English article requested with a Hindi voice (the plugin's admin
    # voice is Hindi) is re-routed to the same-gender English Edge
    # voice. Hindi requests (lang absent or "hi") are untouched.
    voice = req.voice
    if (req.lang or "hi").strip().lower().startswith("en") and voice not in EDGE_VOICES_EN:
        gender = (
            EDGE_VOICES.get(voice)
            or KOKORO_VOICES.get(KOKORO_ALIASES.get(voice, voice))
            or (PIPER_VOICES.get(voice) or (None, "female"))[1]
        )
        voice = "en-IN-PrabhatNeural" if gender == "male" else "en-IN-NeerjaNeural"

    # Edge voice requested -> Edge first, Piper (same gender) as fallback.
    # (English Edge voices have no Piper entry — an Edge failure there
    # surfaces as 502 and the plugin retries later; the Hindi path is
    # unaffected.)
    if voice in EDGE_VOICES or voice in EDGE_VOICES_EN:
        try:
            mp3 = await edge_synthesize(text, voice, req.speed)
            return Response(content=mp3, media_type="audio/mpeg")
        except Exception:
            fallback = EDGE_TO_PIPER.get(voice)
            if fallback and (VOICES_DIR / PIPER_VOICES[fallback][0]).exists():
                mp3 = await run_in_threadpool(piper_synthesize, text, fallback, req.speed)
                return Response(content=mp3, media_type="audio/mpeg")
            raise HTTPException(
                status_code=502,
                detail=f"Edge TTS failed for voice {voice} and no Piper fallback is installed",
            )

    # Kokoro voice requested (raw id or plugin alias) -> Kokoro only,
    # with the same-gender Piper voice as fallback if Kokoro fails.
    kokoro_voice = KOKORO_ALIASES.get(voice, voice)
    if kokoro_voice in KOKORO_VOICES:
        try:
            mp3 = await run_in_threadpool(
                kokoro_synthesize, text, kokoro_voice, req.speed
            )
            return Response(content=mp3, media_type="audio/mpeg")
        except Exception:
            fallback = KOKORO_TO_PIPER.get(kokoro_voice)
            if fallback and (VOICES_DIR / PIPER_VOICES[fallback][0]).exists():
                mp3 = await run_in_threadpool(piper_synthesize, text, fallback, req.speed)
                return Response(content=mp3, media_type="audio/mpeg")
            raise HTTPException(
                status_code=502,
                detail=f"Kokoro TTS failed for voice {kokoro_voice} and no Piper fallback is installed",
            )

    # Piper voice requested directly (legacy names from older settings).
    if voice in PIPER_VOICES:
        if not (VOICES_DIR / PIPER_VOICES[voice][0]).exists():
            raise HTTPException(status_code=400, detail=f"Voice not installed: {voice}")
        mp3 = await run_in_threadpool(piper_synthesize, text, voice, req.speed)
        return Response(content=mp3, media_type="audio/mpeg")

    raise HTTPException(status_code=400, detail=f"Unknown voice: {voice}")


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    return JSONResponse(status_code=500, content={"detail": str(exc)[:300]})
