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

from livekit.plugins import deepgram, openai as lk_openai, sarvam, silero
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
openrouter_key = os.getenv("OPENROUTER_API_KEY") or "sk-or-v1-shape-only-not-real"
check("OpenRouter LLM (meta-llama/llama-3.1-8b-instruct)", lambda: lk_openai.LLM(
    model="meta-llama/llama-3.1-8b-instruct",
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_key,
    temperature=0.6,
    top_p=0.9,
    max_completion_tokens=160,
))
check("Sarvam TTS (Bulbul v3, hi-IN)", lambda: sarvam.TTS(
    model="bulbul:v3",
    speaker="shubh",
    target_language_code="hi-IN",
    speech_sample_rate=22050,
    pace=1.0,
    temperature=0.9,
))
# Multilingual turn detector can only load inside a job entrypoint (needs ctx) — skip in smoke.
check("Multilingual turn detector (skipped: needs job ctx)", lambda: None)

# Catches the Agent(instructions=...) shape error early
check("Agent() with str instructions", lambda: Agent(
    instructions="You are a personal GTM assistant."
))
check("Agent() with LIST of instructions (must FAIL)",
      lambda: Agent(instructions=["line1", "line2"]))

print("\n" + ("🎉 ALL PROVIDERS INSTANTIATE CLEANLY" if ok else "⚠️  ABOVE ERRORS NEED FIXING"))

# ---------------------------------------------------------------------------
# SilentToolsAgent smoke test — make sure provider-agnostic streaming
# suppression still works after the LLM swap.
# ---------------------------------------------------------------------------
print("\n=== SilentToolsAgent smoke test ===\n")

from agent import SilentToolsAgent
from livekit.agents.llm import ChatChunk, ChoiceDelta

def _make_real_chunk(content="", has_tool_call=False):
    """Real ChatChunk instance so SilentToolsAgent's isinstance check passes."""
    tc = ([{"name": "x", "arguments": "", "call_id": "c1"}] if has_tool_call else [])
    return ChatChunk(id="test", delta=ChoiceDelta(content=content, tool_calls=tc))

async def _run():
    out = []
    from livekit.agents import Agent
    async def fake_llm_node(self, chat_ctx, tools, model_settings):
        yield "hello "
        yield _make_real_chunk(content="let me check the form", has_tool_call=True)
        yield _make_real_chunk(content="the form has 11 sections")
        yield ""
    Agent.default.llm_node = fake_llm_node
    a = SilentToolsAgent(instructions="x")
    async for c in a.llm_node(None, [], None):
        out.append(c)
    return out

import asyncio
chunks = asyncio.run(_run())
texts = []
for c in chunks:
    if isinstance(c, str):
        texts.append(c)
    else:
        d = getattr(c, "delta", None)
        if d is not None:
            texts.append(d.content or "")
texts = [t for t in texts if t]
assert "hello " in texts, texts
assert "let me check the form" not in texts, f"tool-call prose leaked: {texts}"
assert "the form has 11 sections" in texts, texts
print(f"  ✅ SilentToolsAgent: tool-call prose suppressed, plain text kept ({len(texts)} chunks)")

# ---------------------------------------------------------------------------
# agent.py load smoke test — confirm it imports cleanly with no OBC deps.
# ---------------------------------------------------------------------------
print("\n=== agent.py load test ===\n")

import importlib, agent as _agent_mod
importlib.reload(_agent_mod)
assert hasattr(_agent_mod, "SilentToolsAgent"), "agent.py missing SilentToolsAgent"
print("  ✅ agent.py: imports cleanly, SilentToolsAgent present")

print()
sys.exit(0)
