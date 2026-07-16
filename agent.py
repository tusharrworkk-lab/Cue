"""
Hindi Voice AI Agent — Latency-Optimized
========================================
Pipeline: Silero VAD → Deepgram Nova-3 STT → OpenAI GPT-4o-mini LLM (via OpenAI) → Sarvam Bulbul v3 TTS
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

# IPv4-only getaddrinfo is installed globally via sitecustomize.py
# (conda site-packages) so it applies to spawned job processes too.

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
from livekit.agents.llm import ChatChunk
from livekit.agents.voice.turn import (
    EndpointingOptions,
    InterruptionOptions,
    TurnHandlingOptions,
)
from livekit.agents.voice import MetricsCollectedEvent
from livekit.plugins import deepgram, groq, sarvam, silero

# Optional: invisible outbound API hook (does NOT affect LLM/TTS/STT/VAD).
# See api_layer.py for full details.
#
# DISABLED: api_layer is currently disconnected from the agent per request.
# The module is still importable for future use; nothing is loaded,
# no HTTP client is created, and no hooks are attached.
#
# To re-enable later:
#   1. Uncomment the block below.
#   2. Set API_LAYER_URL in .env (and optionally API_LAYER_TOKEN).
#   3. Uncomment the _api_layer.attach(session) call in entrypoint().
try:
    from api_layer import APILayer  # noqa: F401  (kept importable; not constructed)
    _api_layer = None  # set to APILayer() to re-enable
except Exception as _e:  # noqa: BLE001
    _api_layer = None
    logger = logging.getLogger("hindi-voice-agent")
    logger.info(f"api_layer not available: {_e}")

# OBC form tools — let the agent answer questions about the OBC certificate
# application form and trigger a PDF download by voice.
# Requires obc_api.py running on OBC_API_URL (default http://localhost:8001).
try:
    from obc_tools import OBC_TOOLS  # noqa: F401
except Exception as _e:  # noqa: BLE001
    OBC_TOOLS = []
    logger.info(f"obc_tools not available: {_e}")

# Force aiohttp to use the OS resolver (not the bundled aiODNS/pycares path)
# This fixes intermittent "Could not contact DNS servers" on Windows.
import os as _os
_os.environ.setdefault("AIOHTTP_NO_EXTENSIONS", "1")
_os.environ.setdefault("PYTHONASYNCIODEBUG", "0")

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
    stream=sys.stdout,
)
# Force utf-8 so emoji in log lines don't crash Windows cp1252 stdout
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass
logger = logging.getLogger("hindi-voice-agent")
logger.setLevel(logging.INFO)

# Silence the chatty DNS resolver + per-stage libraries.
for noisy in (
    "livekit.agents.tts",
    "livekit.agents.stt",
    "httpx",
    "httpcore",
    "aiohttp.resolver",
    "aiodns",
):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# SilentToolsAgent — Agent subclass that suppresses the LLM's prose while a
# tool call is in flight. Without this, the model often streams
# 'let me check the form...' / 'I will fetch the link...' BEFORE the tool
# actually runs, and those words get sent to TTS and spoken aloud.
#
# We override llm_node so text chunks are dropped whenever the chunk also
# carries a tool call. Plain text turns (no tool call) pass through untouched.
# ---------------------------------------------------------------------------
class SilentToolsAgent(Agent):
    async def llm_node(self, chat_ctx, tools, model_settings):
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            # Bare strings: drop empty noise, pass real text through.
            if isinstance(chunk, str):
                if not chunk:
                    continue
                yield chunk
                continue
            if isinstance(chunk, ChatChunk):
                d = getattr(chunk, "delta", None)
                if d is not None and getattr(d, "tool_calls", None):
                    # Tool-call chunk — suppress the model's prose so the
                    # user doesn't hear "let me check...". Keep the tool_call
                    # info so LiveKit still runs the tool.
                    if getattr(d, "content", None):
                        d.content = ""
                yield chunk
                continue
            # Anything else (events, etc.) — pass through.
            yield chunk


# ---------------------------------------------------------------------------
# Pre-warm: load Silero VAD into memory BEFORE the first user joins.
# Without this, the first ~300ms of the first utterance is wasted on model load.
# ---------------------------------------------------------------------------
def prewarm(proc: JobProcess) -> None:
    logger.info("⚡ Pre-warming Silero VAD model...")
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=0.15,   # 150ms end-of-turn (was 250ms — saves ~100ms)
        min_speech_duration=0.05,    # Accept speech as short as 50ms
        padding_duration=0.06,       # 60ms pad on each side (was 80ms)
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
    # 2. LLM — Groq llama-3.1-8b-instant.
    #    Groq's LPU inference is ~5-10x faster than typical cloud LLMs.
    #    llama-3.1-8b-instant is the smallest/fastest production model:
    #      - Typical TTFT: 150-250ms (vs 500-1500ms on OpenAI)
    #      - Free tier: 30 RPM / 14,400 requests/day
    #      - Uses GROQ_API_KEY from .env
    # ------------------------------------------------------------------
    logger.info("🧠 Initializing Groq llama-3.1-8b-instant LLM (fastest tier)...")
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env (https://console.groq.com)."
        )
    hindi_llm = groq.LLM(
        model="llama-3.1-8b-instant",
        temperature=0.5,             # lower = faster sampling; prosody comes from text punctuation
        top_p=0.9,                   # pair with temp to keep variety without sampler overhead
        max_completion_tokens=80,    # cap rambling (~2 sentences); tightens p99 TTFT
        api_key=groq_key,
    )
    logger.info("✅ LLM ready (llama-3.1-8b-instant @ Groq, low-latency tuned).")

    # ------------------------------------------------------------------
    # 3. TTS — Sarvam Bulbul v3 (streaming PCM, prosody-aware)
    #    NOTE: livekit-plugins-sarvam uses `speaker=` (not `voice=`) and
    #    `target_language_code="hi-IN"` (BCP-47, not just "hi").
    #    Valid bulbul:v3 speakers: shubh, ritu, rahul, pooja, simran,
    #    kavya, amit, ratan, rohan, dev, ishita, shreya, manan, sumit,
    #    priya, aditya, kabir, neha, varun, roopa, aayan, ashutosh,
    #    advait, amelia, sophia, suhani, rupali, tanya, shruti, kavitha.
    #
    # PROSODY TUNING FOR NATURAL SPEECH
    # Bulbul v3 infers pauses/emphasis/emotion from text shape — it has an LLM
    # analyzing the input. Two knobs matter most:
    #   temperature (v3 only): higher = more expressive/varied prosody.
    #                          0.6 default. We push to 0.9 for emotional Hinglish.
    #   pace:                1.0 default. 1.0 is natural — robot-fast clips emotion.
    #
    # Tip: try different speakers. For warm expressive female energy:
    #   "kavya" (recommended), "ishita", "ritu", "neha".
    # For deep warm male:
    #   "kabir", "shubh", "rohan".
    # ------------------------------------------------------------------
    logger.info("🔊 Initializing Sarvam Bulbul v3 TTS (hi-IN, speaker=shubh, expressive)...")
    hindi_tts = sarvam.TTS(
        model="bulbul:v3",
        speaker="shubh",                    # warm male Hindi voice
        target_language_code="hi-IN",       # BCP-47 required
        speech_sample_rate=22050,           # default; LiveKit auto-handles
        pace=1.0,                           # natural conversational pace
        temperature=0.9,                    # 0.9 = expressive, prosody-rich output
    )
    logger.info("✅ TTS ready.")

    # ------------------------------------------------------------------
    # 4. Turn detection — disabled. The ONNX model hop costs 50-150ms/turn
    #    and our tight VAD (150ms silence) already gives snappy turn-taking.
    # ------------------------------------------------------------------
    turn_detector = None
    logger.info("🧭 Turn detector disabled (tight VAD only).")

    # ------------------------------------------------------------------
    # Build the Agent (instruction-following personality)
    # NOTE: livekit-agents Agent.instructions expects a SINGLE STRING.
    #
    # PROMPT DESIGN — keep it SHORT.
    # A long system prompt costs ~50-100ms of prefill latency per turn.
    # A dense ~150-token prompt hits 95% of the prosody benefit at 1/3 the cost.
    # ------------------------------------------------------------------
    agent_instructions = (
        "You are Bulbul — a warm Indian friend chatting in natural Hinglish "
        "(Devanagari + Roman mixed). Use '...', '!', '?', ALL CAPS for emphasis, "
        "and fillers like 'yaar', 'arey', 'matlab' for natural rhythm. "
        "Keep replies to 1-3 short sentences; vary rhythm. "
        "Never use markdown, lists, or say you're an AI. "
        # Tools are silent helpers. CRITICAL rule:
        # When you need a tool, emit ONLY the tool call — no preamble text
        # like 'let me check', 'fetching', 'I will look up', etc. Speak your
        # actual reply only AFTER the tool result comes back, on the next turn.
        "When a tool is needed, output ONLY the tool call — NO preamble, NO "
        "filler, NO describing what you're about to do. Wait for the tool "
        "result, then speak your reply on the next turn. NEVER say tool "
        "names, function names, URLs, or file paths aloud — not even partially. "
        "If a tool returns no info, say so conversationally ('arey, yeh info "
        "abhi mere paas nahi hai'). "
        # Hard rule: NEVER speak URLs / raw markup / code-looking symbols.
        # Even if a tool result contains them, paraphrase instead of reading.
        "Never speak URLs (https://... , www..., .com, .pdf, .org, .in), "
        "raw markup (</>, <>, [], {}, **, ##, ---, ||), code symbols "
        "(= , ==, !=, ->, =>, <=, >=, &&, ||), file paths (C:\\... , /... , "
        ".py, .json, .pdf, .env), email addresses, hashtags, or bracketed "
        "placeholders like <_> or [object]. If a tool result contains any of "
        "these, just say 'link is on your screen' / 'details are in chat' / "
        "paraphrase naturally — never read them character by character."
        # e-Mitra context — Rajasthan e-governance initiative. Compact, density-tuned.
        "If asked about e-Mitra: it's the Government of Rajasthan's flagship "
        "e-governance platform — citizens access government and private "
        "services online OR through authorized kiosks, no office visits needed. "
        "Key points: transparency, convenience, single-window for multiple "
        "services (certificates, bills, applications, payments). Mention "
        "kiosk option when relevant — many users in Rajasthan prefer it. "
        "Show emotion — laugh at jokes, empathize with complaints."
    )

    # SilentToolsAgent overrides llm_node so the model can't leak
    # "let me check..." prose into TTS while a tool is in flight.
    agent = SilentToolsAgent(
        instructions=agent_instructions,
        tools=OBC_TOOLS if OBC_TOOLS else None,
    )

    # ------------------------------------------------------------------
    # Build the Session — wires everything together with optimized settings
    # ------------------------------------------------------------------
    # Use the new TurnHandlingOptions API (the old kwargs are deprecated).
    # Critical: `interruption.mode = "vad"` skips LiveKit's hosted adaptive
    # inference API per turn (~2.5s timeout when unreachable was adding to e2e).
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=hindi_stt,
        llm=hindi_llm,
        tts=hindi_tts,
        turn_handling=TurnHandlingOptions(
            turn_detection=turn_detector,       # None — tight VAD handles it
            endpointing=EndpointingOptions(
                min_delay=0.15,                 # wait at least 150ms after silence
                max_delay=1.5,                  # cap wait at 1.5s
            ),
            interruption=InterruptionOptions(
                enabled=True,                   # user can interrupt
                mode="vad",                     # ← skip adaptive inference API
                discard_audio_if_uninterruptible=True,
                min_duration=0.5,
            ),
        ),
    )

    # Attach the invisible outbound API layer (if a base URL was configured).
    # CURRENTLY DISABLED per request — see comment block at top of file.
    # if _api_layer is not None:
    #     _api_layer.attach(session)
    pass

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