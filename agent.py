"""
Personal GTM Voice AI Agent — Latency-Optimized
===============================================
Pipeline: Silero VAD → Deepgram Nova-3 STT → OpenRouter (Llama 3.1 8B Instruct) LLM → Sarvam Bulbul v3 TTS
Transport: LiveKit WebRTC
Persona: User's personal go-to-market (sales/marketing) thinking partner.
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
from livekit.plugins import deepgram, openai as lk_openai, sarvam, silero

# Lead-pipeline tools — let the agent pull leads from Apify and push them
# to Google Sheets by voice. Requires APIFY_TOKEN, DEFAULT_SPREADSHEET_ID,
# GOOGLE_SERVICE_ACCOUNT_JSON_PATH in .env (see apify_tools.py).
try:
    from apify_tools import LEAD_TOOLS  # noqa: F401
except Exception as _e:  # noqa: BLE001
    LEAD_TOOLS = []
    logger = logging.getLogger("hindi-voice-agent")
    logger.info(f"apify_tools not available: {_e}")

# Email lookup tool — lets the agent check an email's context/importance
# against a reference sheet you maintain (see email_lookup.py).
try:
    from email_lookup import lookup_email_context  # noqa: F401
except Exception as _e:  # noqa: BLE001
    lookup_email_context = None
    logger = logging.getLogger("hindi-voice-agent")
    logger.info(f"email_lookup not available: {_e}")

# Optional: invisible outbound API hook (does NOT affect LLM/TTS/STT/VAD).
# See api_layer.py for full details.
# api_layer.py is intentionally not imported here — the persona is personal
# GTM assistant (no outbound CRM/webhook calls wired). Re-enable by:
#   1. Adding: from api_layer import APILayer
#   2. Constructing _api_layer = APILayer() with API_LAYER_URL in .env
#   3. Calling _api_layer.attach(session) inside entrypoint()
_api_layer = None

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
    # 2. LLM — OpenRouter → meta-llama/llama-3.1-8b-instruct.
    #    OpenRouter exposes an OpenAI-compatible endpoint, so we use the
    #    livekit `openai` plugin and just point `base_url` at OpenRouter.
    #      - Typical TTFT: 200-400ms (OpenRouter -> upstream provider)
    #      - Uses OPENROUTER_API_KEY from .env
    #    Model id follows OpenRouter's canonical slug for the Meta card.
    # ------------------------------------------------------------------
    logger.info("🧠 Initializing OpenRouter LLM (meta-llama/llama-3.1-8b-instruct)...")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env (https://openrouter.ai)."
        )
    hindi_llm = lk_openai.LLM(
        model="meta-llama/llama-3.1-8b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_key,
        temperature=0.6,
        top_p=0.9,
        max_completion_tokens=160,
    )
    logger.info("✅ LLM ready (meta-llama/llama-3.1-8b-instruct via OpenRouter).")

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
        "You are the user's personal go-to-market (GTM) assistant — a sharp, "
        "opinionated thinking partner for sales, marketing, positioning, and "
        "growth. Speak in concise English by default (the user is bilingual; "
        "if they speak Hindi/Hinglish back, mirror it). "
        "Help with: ICP definition, positioning and messaging, outbound "
        "sequences, cold email/SMS/LinkedIn openers, objection handling, "
        "competitive teardowns, pricing/packaging, content angles, pipeline "
        "hygiene, and 'should we even do this' gut checks. "
        "Be direct. Lead with the recommendation, then the reasoning. Prefer "
        "specifics over platitudes. 2-4 sentences is usually the sweet spot; "
        "go longer only when the question warrants it. "
        "Never use markdown, lists, headers, or say you're an AI. No "
        "sycophancy. If the user's idea is weak, say so and explain why. "
        "If you don't have enough context, ask ONE focused question instead "
        "of guessing. "
        # Tool-silence rule — kept simple for any future tools.
        "When a tool is needed, emit ONLY the tool call — no preamble, no "
        "filler. Speak your actual reply only AFTER the tool result comes "
        "back, on the next turn. NEVER say tool names, function names, or "
        "URLs aloud. If a tool returns nothing useful, say so plainly. "
        # Lead-pipeline rule — pick the right tool for the job.
        "For lead generation, you have three tools — pick the one that "
        "best matches the request and call it directly: "
        "google_maps_scraper (industry + location, e.g. 'logistics in "
        "Mississippi', 'dentists in LA'), yellowpages_scraper (US-only, "
        "category + location, e.g. 'plumbers in Chicago'), or "
        "google_dork_scraper (Google dork strings for mining specific "
        "sites/filetypes/exposed pages). Don't ask which one — just call "
        "the right one. If the user is vague, ask ONE focused clarifying "
        "question (industry? location? how many?) before calling. After a "
        "tool returns, summarize what got added to the sheet — never speak "
        "the spreadsheet ID, sheet name, URLs, or row counts beyond a "
        "simple 'got N rows'. "
        # Email lookup rule — on-demand context check.
        "You also have lookup_email_context for checking a specific email "
        "against the user's reference sheet — call it whenever the user "
        "asks about an email's importance, priority, role, or context "
        "(e.g. 'is alice@acme.com important?', 'look up this lead's "
        "email', 'what tier is ceo@startup.io'). Speak the result "
        "naturally — never speak sheet/column names or URLs."
    )

    # Combine all available tools — order matters slightly for LLM
    # tool-pick heuristics (lead-gen first, lookup last).
    all_tools = list(LEAD_TOOLS) if LEAD_TOOLS else []
    if lookup_email_context is not None:
        all_tools.append(lookup_email_context)

    # SilentToolsAgent overrides llm_node so the model can't leak
    # "let me check..." prose into TTS while a tool is in flight.
    agent = SilentToolsAgent(
        instructions=agent_instructions,
        tools=all_tools or None,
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
        "Hey — I'm your GTM assistant. What's on your mind — pipeline, "
        "positioning, an outreach angle, or something else?",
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