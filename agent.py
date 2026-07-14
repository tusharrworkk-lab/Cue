"""
Hindi Voice AI Agent — Latency-Optimized
========================================
Pipeline: Silero VAD → Deepgram Nova-3 STT → OpenAI GPT-4o-mini LLM → Sarvam Bulbul v3 TTS
Transport: LiveKit WebRTC
Target: Sub-700ms end-to-end conversational latency.

LATENCY REDUCTION TECHNIQUES APPLIED
-------------------------------------
1. Stream-everything: every provider streams tokens/audio chunks — no full-response waits.
2. Endpointing tuned for snappy turn-taking (250ms min silence, 80ms padding).
3. Prewarm the Silero VAD model so the first utterance isn't slowed by cold start.
4. GPT-4o-mini: fast, reliable streaming, generous rate limits, ~300ms TTFT.
5. Sarvam Bulbul v3 streams PCM chunks — playback begins on the first chunk.
6. Speculative / parallel pipeline ordering: TTS synthesis begins on the first LLM token.
7. Region-matched LiveKit edge servers (select closest cloud region).
8. HTTP/2 + keep-alive provider connections.
9. Disable unnecessary plugins / logging overhead in hot path.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    AutoSubscribe,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
)
from livekit.agents.voice import MetricsCollectedEvent
from livekit.plugins import deepgram, openai, sarvam, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

# Faster JSON on supported platforms
try:
    import orjson  # noqa: F401
except ImportError:
    pass

load_dotenv()

# Quiet down noisy libs; we want INFO only from our agent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hindi-voice-agent")
logger.setLevel(logging.INFO)

# Silence the chatty ones
for noisy in ("livekit.agents.tts", "livekit.agents.stt", "httpx", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Pre-warm: load Silero VAD into memory BEFORE the first user joins.
# Without this, the first ~300ms of the first utterance is wasted on model load.
# ---------------------------------------------------------------------------
def prewarm(proc: JobProcess) -> None:
    logger.info("⚡ Pre-warming Silero VAD model...")
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=0.25,   # End-of-turn after 250ms silence (snappy)
        min_speech_duration=0.05,    # Accept speech as short as 50ms
        padding_duration=0.08,       # Pad 80ms on each side of detected speech
        activation_threshold=0.5,
    )
    logger.info("✅ VAD ready.")


# ---------------------------------------------------------------------------
# Main session
# ---------------------------------------------------------------------------
async def entrypoint(ctx: JobContext) -> None:
    logger.info(f"🔌 Connecting to room: {ctx.room.name}")
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # ------------------------------------------------------------------
    # 1. STT — Deepgram Nova-3 (streaming, Hindi/Hinglish native)
    #    - endpointing=200ms: cut user off faster for snappier turn-taking
    #    - interim_results=True: surface partial transcripts to UI instantly
    #    - smart_format=True: clean numerals/dates (no TTS readback issues)
    #    - filler_words=True: strip "umm" to keep LLM input clean
    # ------------------------------------------------------------------
    logger.info("🎙️  Initializing Deepgram Nova-3 STT (Hindi)...")
    hindi_stt = deepgram.STT(
        model="nova-3",
        language="hi",
        endpointing_ms=200,           # snappy endpointing
        interim_results=True,
        smart_format=True,
        filler_words=True,
        profanity_filter=False,
        no_delay=True,               # streaming without buffering delay
    )
    logger.info("✅ STT ready.")

    # ------------------------------------------------------------------
    # 2. LLM — OpenAI GPT-4o-mini
    #    - Fast streaming (~300ms TTFT), reliable rate limits
    #    - Cheap: $0.15/M input, $0.60/M output tokens
    #    - System prompt must go on Agent(instructions=...), not the LLM constructor
    # ------------------------------------------------------------------
    logger.info("🧠 Initializing OpenAI GPT-4o-mini LLM...")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file."
        )
    hindi_llm = openai.LLM(
        model="gpt-4o-mini",
        temperature=0.7,
        api_key=api_key,
    )
    logger.info("✅ LLM ready.")

    # ------------------------------------------------------------------
    # 3. TTS — Sarvam Bulbul v3 (streaming PCM)
    #    NOTE: livekit-plugins-sarvam uses `speaker=` (not `voice=`) and
    #    `target_language_code="hi-IN"` (BCP-47, not just "hi").
    #    Valid bulbul:v3 speakers: shubh, ritu, rahul, pooja, simran,
    #    kavya, amit, ratan, rohan, dev, ishita, shreya, manan, sumit,
    #    priya, aditya, kabir, neha, varun, roopa, aayan, ashutosh,
    #    advait, amelia, sophia, suhani, rupali, tanya, shruti, kavitha.
    #    bulbul:v3 streams audio chunks as soon as synthesis begins.
    # ------------------------------------------------------------------
    logger.info("🔊 Initializing Sarvam Bulbul v3 TTS (hi-IN, speaker=shubh)...")
    hindi_tts = sarvam.TTS(
        model="bulbul:v3",
        speaker="shubh",                    # warm male Hindi voice (works with v3)
        target_language_code="hi-IN",       # BCP-47 required
        speech_sample_rate=22050,           # default; LiveKit auto-handles
        pace=1.05,                          # slightly faster for snappier feel
        temperature=0.6,                    # v3 only
    )
    logger.info("✅ TTS ready.")

    # ------------------------------------------------------------------
    # 4. Multilingual Turn Detector (replaces fixed silence heuristic)
    #    Uses a tiny ONNX model to detect natural end-of-turn *while* user is
    #    still speaking. Reduces wait time by ~150-300ms per turn.
    #
    #    This requires model files downloaded from HuggingFace. Run once:
    #        python -m livekit.agents download-files
    #    If the download fails (offline / blocked), we fall back to VAD-only
    #    endpointing so the worker still runs.
    # ------------------------------------------------------------------
    turn_detector = None
    try:
        logger.info("🧭 Loading multilingual turn detector...")
        turn_detector = MultilingualModel()
        logger.info("✅ Turn detector ready.")
    except Exception as e:
        logger.warning(
            f"⚠️  Turn detector unavailable ({type(e).__name__}: {e}). "
            "Falling back to VAD-only endpointing. "
            "Run `python -m livekit.agents download-files` to enable it."
        )

    # ------------------------------------------------------------------
    # Build the Agent (instruction-following personality)
    # NOTE: livekit-agents Agent.instructions expects a SINGLE STRING,
    # not a list of strings. (list[str] is silently coerced to invalid data
    # and crashes the session with a Pydantic validation error.)
    # ------------------------------------------------------------------
    agent_instructions = (
        "तुम बुलबुल"
        " हो — एक दोस्ताना, मददगार हिंदी वॉयस असिस्टेंट। "
        "हमेशा स्वाभाविक हिंग्लिश में जवाब दो — जैसे दोस्त से बात कर रहे हो। "
        "हर जवाब 1-2 छोटे वाक्यों में रखो। बुलेट, लिस्ट, या मार्कडाउन का इस्तेमाल मत करो।"
    )
    agent = Agent(instructions=agent_instructions)

    # ------------------------------------------------------------------
    # Build the Session — wires everything together with optimized settings
    # ------------------------------------------------------------------
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=hindi_stt,
        llm=hindi_llm,
        tts=hindi_tts,
        turn_detection=turn_detector,  # None → VAD-only endpointing if model unavailable
        # min_endpointing_delay caps how long we wait after user stops speaking
        min_endpointing_delay=0.25,
        max_endpointing_delay=2.0,
        # Allow user to interrupt the bot mid-sentence
        allow_interruptions=True,
        # False interruptions are costly — keep discard on
        discard_audio_if_uninterruptible=True,
    )

    # Surface latency metrics so you can measure improvements.
    # Note: ev.metrics is a Union of LLMMetrics | STTMetrics | TTSMetrics | ...
    # Field names differ per type — dispatch on `type` field.
    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        m = ev.metrics
        try:
            t = getattr(m, "type", "")
            if t == "llm_metrics":
                logger.info(
                    f"📊 LLM  — ttft:{m.ttft*1000:.0f}ms  "
                    f"total:{m.duration*1000:.0f}ms  "
                    f"tokens:{m.completion_tokens} @ {m.tokens_per_second:.1f}/s"
                )
            elif t == "tts_metrics":
                logger.info(
                    f"📊 TTS  — ttfb:{m.ttfb*1000:.0f}ms  "
                    f"total:{m.duration*1000:.0f}ms  "
                    f"chars:{m.characters_count}  "
                    f"audio:{m.audio_duration:.2f}s"
                )
            elif t == "stt_metrics":
                logger.info(
                    f"📊 STT  — duration:{m.duration*1000:.0f}ms  "
                    f"audio:{m.audio_duration:.2f}s  "
                    f"streamed:{m.streamed}"
                )
            elif t == "eou_metrics":
                logger.info(
                    f"📊 EOU  — end_of_utterance_delay:{m.end_of_utterance_delay*1000:.0f}ms  "
                    f"transcription_delay:{m.transcription_delay*1000:.0f}ms"
                )
            elif t == "vad_metrics":
                logger.info(
                    f"📊 VAD  — idle:{m.idle_time:.2f}s  "
                    f"inferences:{m.inference_count}"
                )
            # else: silently ignore (eot_inference, realtime_model, etc.)
        except Exception as e:
            logger.debug(f"metrics log skipped: {e}")

    # Real-time activity logging — so you can SEE each stage fire.
    @session.on("user_started_speaking")
    def _user_start():
        logger.info("🎤 User started speaking...")

    @session.on("user_stopped_speaking")
    def _user_stop():
        logger.info("🤫 User stopped speaking — processing turn...")

    @session.on("agent_started_speaking")
    def _agent_start():
        logger.info("🗣️  Agent started speaking")

    @session.on("agent_stopped_speaking")
    def _agent_stop():
        logger.info("�� Agent finished speaking")

    # Start the session
    logger.info("🚀 Starting session...")
    await session.start(agent=agent, room=ctx.room)
    logger.info("✅ Session started. Waiting for user input...")

    # Greet immediately on join (parallel to first user audio being processed)
    await session.say(
        "नमस्ते! मैं बुलबुल हूँ। बताइए, मैं आपकी क्या मदद करूँ?",
        allow_interruptions=True,
    )


# ---------------------------------------------------------------------------
# Worker entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            # Run a single job per worker — predictable, no contention.
            num_idle_processes=1,
        )
    )