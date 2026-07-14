# Hindi Voice AI Agent — Low Latency Edition

A production-grade, **sub-700ms end-to-end** conversational Hindi/Hinglish voice agent built on LiveKit.

**Pipeline:** `Silero VAD → Deepgram Nova-3 STT → Gemini 1.5 Flash LLM → Sarvam Bulbul v3 TTS`
**Transport:** LiveKit WebRTC (lowest-latency real-time media)

---

## 1. Quick Start

### 1.1 Prerequisites
- Python **3.10+**
- A microphone (for `console` mode) or browser (for `dev` mode)
- Free API accounts:
  - [LiveKit Cloud](https://cloud.livekit.io) — WebRTC infrastructure
  - [Deepgram](https://deepgram.com) — STT (free tier: $200 credit)
  - [Google AI Studio](https://aistudio.google.com) — Gemini (free tier: generous)
  - [Sarvam AI](https://sarvam.ai) — Bulbul v3 TTS (free tier available)

### 1.2 Setup
```bash
# Windows (Git Bash)
python -m venv venv
source venv/Scripts/activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### 1.3 Configure
```bash
cp .env.example .env
# Edit .env with your API keys
```

### 1.4 Run

**Option A — Console mode** (mic + speakers, fastest local testing):
```bash
python agent.py console
```

**Option B — Dev mode** (browser via LiveKit Playground):
```bash
python agent.py dev
```
Then open [LiveKit Agents Playground](https://agents-playground.livekit.io), paste your `LIVEKIT_URL`, generate a token, click Connect.

---

## 2. Latency Optimizations Applied

The agent targets **sub-700ms end-to-end latency** (user stops speaking → bot audio starts playing).

| # | Optimization | Where | Time Saved |
|---|---|---|---|
| 1 | **Streaming end-to-end** — every stage streams; TTS starts on the first LLM token | LiveKit pipeline | ~400-600ms vs buffered |
| 2 | **Silero VAD prewarmed** in `prewarm()` | `agent.py` | ~300ms on first turn |
| 3 | **Tight endpointing** — 200ms silence = turn end (Deepgram + VAD) | `deepgram.STT` + `VAD` | ~200-400ms/turn |
| 4 | **Multilingual turn detector** — predicts end-of-turn while user still talks | `MultilingualModel` | ~150-300ms/turn |
| 5 | **Deepgram Nova-3 + `no_delay`** | `deepgram.STT` | ~100-200ms vs default |
| 6 | **Gemini 1.5 Flash** — fastest Google LLM | `google.LLM` | ~300-500ms vs Pro |
| 7 | **Short 1-2 sentence system prompt** — fewer output tokens | `system_instruction` | ~200-400ms LLM time |
| 8 | **Sarvam Bulbul v3** — streaming PCM @ 24kHz native rate | `sarvam.TTS` | ~150-250ms vs offline TTS |
| 9 | **Interim STT results** — partial transcripts visible during speech | `interim_results=True` | UX (perceived latency) |
| 10 | **Match sample rate to pipeline** — no resample overhead | `sample_rate=24000` | ~10-30ms |
| 11 | **Log noise suppressed** | `logging.basicConfig` | ~5-15ms/call |
| 12 | **LiveKit Cloud region pinning** — pick nearest edge (e.g. `ap-south-1` for India) | LiveKit dashboard | 50-150ms RTT |

---

## 3. Further Latency Wins (Beyond Default Code)

### 3.1 Pick the closest LiveKit region
In your LiveKit Cloud dashboard, create/pin a project in **`ap-south-1` (Mumbai)** or **`ap-southeast-1` (Singapore)** for Indian users. 50-150ms RTT savings.

### 3.2 Use HTTP/2 (already enabled in `requirements.txt` via `httpx[http2]`)
Provider connections reuse TLS + multiplexing.

### 3.3 Edge TTS caching (advanced)
If your bot repeats common phrases, pre-render them and `session.say()` a cached file — drops TTS to ~10ms.

### 3.4 Switch to Groq for LLM (fastest, ~150ms TTFT)
```python
# pip install livekit-plugins-groq
from livekit.plugins import groq

hindi_llm = groq.LLM(
    model="llama-3.1-8b-instant",
    system_instruction=system_instruction,
)
```
Test it — Groq often beats Gemini Flash on time-to-first-token.

### 3.5 Smaller VAD model
Silero is already tiny (~2MB). For mobile/edge, swap to `ten-vad` (LiveKit also supports it).

### 3.6 Disable unused STT features
If you don't need interim UI, set `interim_results=False` — saves a few ms of network.

### 3.7 Run on a VPS near your users
Deploy the worker in Mumbai/Bangalore (DigitalOcean / AWS `ap-south-1`). 5-15ms RTT to LiveKit edge.

### 3.8 Avoid hot-reload
Always run production with `python agent.py start` (not `dev` or `console`).

### 3.9 Pin and warm provider pools
The first connection pays a TLS handshake (~100-200ms). Pre-create the LLM/TTS objects in `prewarm()` and reuse across sessions.

### 3.10 Reduce audio frame size
In `AgentSession`, use `audio_buffer_size=20` (default 50ms) — playback starts ~30ms sooner.

---

## 4. Measuring Latency

The agent logs per-turn metrics:
```
📊 latency — STT:180ms  LLM:240ms  TTS:210ms  TOTAL e2e:680ms
```

For real-time observability, send these to your dashboard (Prometheus, etc.) via the `metrics_collected` event handler.

---

## 5. Production Deployment

```bash
# Run worker (production)
python agent.py start

# Or with Docker
docker build -t bulbul-voice .
docker run --env-file .env bulbul-voice
```

**Recommended hosting**: AWS Mumbai (`ap-south-1`) or DigitalOcean Bangalore — within 5ms of LiveKit's regional edge.

---

## 6. Cost Estimate (per 1M seconds of conversation)
| Provider | Cost |
|---|---|
| LiveKit Cloud | $0.004/min = ~$66 |
| Deepgram Nova-3 | $0.0043/min = ~$72 |
| Gemini 1.5 Flash | ~$15 |
| Sarvam Bulbul v3 | ~$30 |
| **Total** | **~$185 / 1M seconds (~277 hours)** |

**~$0.67 per hour of conversation** — among the cheapest voice agents in production.

---

## 7. Troubleshooting

- **"Module not found"** → Ensure venv is activated (`source venv/Scripts/activate`).
- **No audio in console mode** → Check mic permissions; macOS requires `System Settings → Privacy → Microphone`.
- **High latency** → Check `LIVEKIT_URL` is the closest region; verify `ap-south-1` for India.
- **STT gibberish in console mode** → Console mode echoes mic → speaker. Use headphones or `dev` mode.
- **Sarvam auth error** → Verify `SARVAM_API_KEY` and that Bulbul v3 is enabled on your account.

---

Built with LiveKit Agents · Deepgram · Gemini · Sarvam AI
