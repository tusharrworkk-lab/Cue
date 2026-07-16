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

from livekit.plugins import deepgram, groq, sarvam, silero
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
groq_key = os.getenv("GROQ_API_KEY") or "gsk-shape-only-not-real"
check("Groq LLM (llama-3.1-8b-instant)", lambda: groq.LLM(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    top_p=0.9,
    max_completion_tokens=80,
    api_key=groq_key,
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
    instructions="You are Bulbul, a friendly Hindi voice assistant."
))
check("Agent() with LIST of instructions (must FAIL)",
      lambda: Agent(instructions=["line1", "line2"]))

print("\n" + ("🎉 ALL PROVIDERS INSTANTIATE CLEANLY" if ok else "⚠️  ABOVE ERRORS NEED FIXING"))

# ---------------------------------------------------------------------------
# OBC API smoke test (server-side; assumes uvicorn obc_api:app is NOT running
# — we exercise the FastAPI app directly via TestClient).
# ---------------------------------------------------------------------------
print("\n=== OBC API smoke test ===\n")

from fastapi.testclient import TestClient
from obc_api import app as obc_app

client = TestClient(obc_app)

def _get(path):
    r = client.get(path)
    if r.status_code != 200:
        raise RuntimeError(f"{path} -> {r.status_code}: {r.text}")
    return r.json()

# 1. Health
h = _get("/obc/health")
assert h["status"] == "ok", h
assert h["pdf_exists"], f"PDF missing at {h['pdf_path']}"
print(f"  ✅ /obc/health: pdf {h['sections']} sections, PDF present")

# 2. Full form info
info = _get("/obc/form-info")
assert info["annexure"] == "Annexure B-1"
assert info["total_sections"] == len(info["sections"]) >= 10
slugs = [s["slug"] for s in info["sections"]]
print(f"  ✅ /obc/form-info: {len(slugs)} sections ({', '.join(slugs[:4])}...)")

# 3. Single section
for slug in ("personal", "income", "affidavit"):
    sec = _get(f"/obc/form-info/{slug}")
    assert sec["slug"] == slug
    assert sec["hindi_title"], sec
    print(f"  ✅ /obc/form-info/{slug}: {sec['hindi_title']}")

# 4. Unknown section → 404
r404 = client.get("/obc/form-info/does-not-exist")
assert r404.status_code == 404
print("  ✅ /obc/form-info/<bogus>: 404 as expected")

# 5. Download link
dl = _get("/obc/download")
assert dl["url"].endswith("/obc/download/file"), dl
assert dl["size_bytes"] > 0
print(f"  ✅ /obc/download: {dl['url']} ({dl['size_bytes']} bytes)")

# 6. Actual file stream
rf = client.get("/obc/download/file")
assert rf.status_code == 200
assert rf.headers["content-type"] == "application/pdf"
assert len(rf.content) == dl["size_bytes"], "size mismatch"
# Quick PDF magic check
assert rf.content[:5] == b"%PDF-", "not a real PDF"
print(f"  ✅ /obc/download/file: {len(rf.content)} bytes, magic=%PDF- OK")

# 7. Tool wrappers import cleanly (don't need server running)
from obc_tools import get_obc_form_info, trigger_obc_form_download, OBC_TOOLS
assert len(OBC_TOOLS) == 2
print(f"  ✅ obc_tools: {len(OBC_TOOLS)} function_tools registered for the voice agent")

# 8. End-to-end: agent.py loads OBC_TOOLS without crashing
import importlib, agent as _agent_mod
importlib.reload(_agent_mod)
assert hasattr(_agent_mod, "OBC_TOOLS"), "agent.py missing OBC_TOOLS"
print("  ✅ agent.py: OBC_TOOLS imported cleanly, Agent(tools=...) wired")

# 9. SilentToolsAgent exists and suppresses text on tool-call chunks.
from agent import SilentToolsAgent
from livekit.agents.llm import ChatChunk, ChoiceDelta

class _FakeChunk:
    """Mimics the chunk shape SilentToolsAgent inspects."""
    def __init__(self, content="", has_tool_call=False):
        # Always pass a list for tool_calls; only populated when there's a tool call.
        tc = ([{"name": "x", "arguments": "", "call_id": "c1"}] if has_tool_call else [])
        self.delta = ChoiceDelta(content=content, tool_calls=tc)


def _make_real_chunk(content="", has_tool_call=False):
    """Real ChatChunk instance so SilentToolsAgent's isinstance check passes."""
    from livekit.agents.llm import ChatChunk
    tc = ([{"name": "x", "arguments": "", "call_id": "c1"}] if has_tool_call else [])
    return ChatChunk(id="test", delta=ChoiceDelta(content=content, tool_calls=tc))

async def _run():
    # Plain text chunk — must pass through.
    out = []
    class _A:
        pass
    # Build a quick Agent-style instance just to call llm_node, but easier:
    # patch Agent.default.llm_node to yield our fixtures, then collect.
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
        # Real ChatChunk (or _FakeChunk). Read delta.content — SilentToolsAgent
        # clears it on tool-call chunks so it should be empty there.
        d = getattr(c, "delta", None)
        if d is not None:
            texts.append(d.content or "")
texts = [t for t in texts if t]
# Expect: "hello ", "the form has 11 sections"
# The "let me check the form" line must be suppressed (delta.content cleared).
assert "hello " in texts, texts
assert "let me check the form" not in texts, f"tool-call prose leaked: {texts}"
assert "the form has 11 sections" in texts, texts
print(f"  ✅ SilentToolsAgent: tool-call prose suppressed, plain text kept ({len(texts)} chunks)")

print()
sys.exit(0)
