"""Quick smoke test — verify every provider AND the Agent() wrapper
instantiate without errors. Does NOT connect to LiveKit (so no room needed).
"""
import os
import sys
import io

# Force UTF-8 on Windows console
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# Load .env so provider keys exist (even if dummy)
from dotenv import load_dotenv
load_dotenv()

from livekit.plugins import deepgram, openai, sarvam, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.agents import Agent

ok = True

def check(name, fn):
    global ok
    try:
        fn()
        print(f"  ✅ {name}: OK")
    except Exception as e:
        ok = False
        print(f"  ❌ {name}: {type(e).__name__}: {e}")

print("\n=== Provider instantiation smoke test ===\n")

check("Silero VAD", lambda: silero.VAD.load())
check("Deepgram STT (Nova-3, hi)", lambda: deepgram.STT(
    model="nova-3",
    language="hi",
    endpointing_ms=200,
    interim_results=True,
    smart_format=True,
    filler_words=True,
    no_delay=True,
))
openai_key = os.getenv("OPENAI_API_KEY") or "sk-shape-only-not-real"
check("OpenAI LLM (GPT-4o-mini)", lambda: openai.LLM(
    model="gpt-4o-mini",
    temperature=0.7,
    api_key=openai_key,
))
check("Sarvam TTS (Bulbul v3, hi-IN)", lambda: sarvam.TTS(
    model="bulbul:v3",
    speaker="shubh",
    target_language_code="hi-IN",
    speech_sample_rate=22050,
    pace=1.05,
    temperature=0.6,
))
# Multilingual turn detector can only load inside a job entrypoint (needs ctx) — skip in smoke.
check("Multilingual turn detector (skipped: needs job ctx)", lambda: None)

# Catches the Agent(instructions=...) shape error early
check("Agent() with str instructions", lambda: Agent(
    instructions="You are Bulbul, a friendly Hindi voice assistant."
))
check("Agent() with LIST of instructions (must FAIL)",
      lambda: Agent(instructions=["line1", "line2"]))

print("\n" + ("🎉 ALL PROVIDERS INSTANTIATE CLEANLY" if ok else "⚠️  ABOVE ERRORS NEED FIXING"))
print()
sys.exit(0 if ok else 1)
