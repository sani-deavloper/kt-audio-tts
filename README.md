# KhabarTez24 Hindi TTS Service

Self-hosted, open-source Hindi text-to-speech microservice for the
**kt-audio-news** WordPress plugin. No paid APIs.

## Engine & voices

- **Primary engine:** Microsoft Edge TTS (python package `edge-tts`) —
  free neural voices, far more natural than Piper:
  `hi-IN-SwaraNeural` (female, **default**) and `hi-IN-MadhurNeural`
  (male). Needs outbound internet to Microsoft's speech endpoint.
- **Fallback engine:** [Piper TTS](https://github.com/rhasspy/piper) —
  fast, local neural TTS (MIT licence), runs on CPU. Used automatically
  when an Edge synthesis fails (same-gender voice), and directly when a
  Piper voice name is requested.
- **Piper voices:** official `hi_IN` voices from
  [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)
  (`hi/hi_IN/…`), all medium quality, 22,050 Hz:

  | Voice | Gender | Training data | Data licence |
  |---|---|---|---|
  | `hi_IN-priyamvada-medium` (default) | Female | AI4Bharat IndicNLP corpus | CC BY-NC-SA 4.0 (dataset) |
  | `hi_IN-pratham-medium` | Male | IITM IndicTTS "Hindi Mono Male" | IITM IndicTTS licence |

  ⚠️ Licence note: the pratham/priyamvada training *datasets* are
  CC BY-NC-SA 4.0. The site owner should review whether that is acceptable
  for their use; rohan (IITM) carries its own licence terms. Piper itself
  is MIT. Nothing here is pirated; all models come from the official
  Piper voices repository.

## Run locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # ffmpeg must be on PATH
export KT_TTS_API_KEY='choose-a-long-secret'
uvicorn app:app --host 0.0.0.0 --port 8000
```

Voice `.onnx` + `.onnx.json` files go in `voices/` (see render.yaml for
the exact download URLs).

## API

- `GET /health` → `{"status":"ok","engine":"edge-tts","fallback_engine":"piper","default":"hi-IN-SwaraNeural","voices":[…]}`
- `GET /voices` → available voices (each with its `engine`) + default
- `POST /tts` — header `X-API-Key: <KT_TTS_API_KEY>`,
  body `{"text": "…", "voice": "hi-IN-SwaraNeural", "speed": 1.0, "lang": "hi"}`
  (`lang` optional, default `"hi"`; with `lang: "en"` a Hindi voice is
  swapped for the same-gender English Edge voice — en-IN-NeerjaNeural /
  en-IN-PrabhatNeural — so English text is never read in a Hindi voice)
  → `audio/mpeg` (MP3 mono 48 kbps). Text is split on sentence boundaries
  (। . ! ? …) into ≤600-char chunks, synthesised, concatenated — the full
  text is always spoken, never truncated to the first chunk.
  Optional env `KT_TTS_EDGE_PROXY` sets an outbound proxy for the Edge
  websocket (only for networks that force one; leave unset on Render).

## Deploy (Render free tier)

Use `render.yaml` (Blueprint) or any Python host with the Procfile:
build installs ffmpeg + requirements + downloads the two default voices;
set `KT_TTS_API_KEY` in the dashboard. See `../INSTALL.md` for the full
step-by-step.
