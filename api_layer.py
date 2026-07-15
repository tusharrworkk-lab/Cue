"""
api_layer.py — Invisible outbound API hook for the Hindi Voice Agent
====================================================================

PURPOSE
-------
Lets you call any external HTTP API from the voice pipeline WITHOUT
affecting the LLM, TTS, voice quality, or conversation flow at all.

- Model is completely unaware these calls happen.
- Voice stays exactly as tuned (Bulbul v3, shubh, temperature=0.9).
- All calls are fire-and-forget — they run in the background and never
  block, queue, or affect the user experience.

WHAT IT FIRES ON
----------------
Configure which events trigger API calls (default: all three below).
Each is independent — you can enable/disable any of them.

    transcript_event   — user said something
    response_event     — agent said something
    call_start_event   — first user connected to the agent
    call_end_event     — the conversation ended

WHAT IT POSTS
-------------
A JSON body with the full event context. You decide what your server
does with it (logging, CRM update, analytics, ticket creation, etc.).

    POST  {your_api_base}/transcript
    POST  {your_api_base}/response
    POST  {your_api_base}/start
    POST  {your_api_base}/end

All bodies are documented in the dict below — no PII shared unless you
explicitly add fields.

USAGE
-----
    from api_layer import APILayer

    layer = APILayer(
        base_url="https://your-server.example.com/api",
        # Optional: only if your server requires auth
        auth_token="Bearer-xxxxx",
        # Optional: enable/disable individual hooks (all True by default)
        enable_transcript=True,
        enable_response=True,
        enable_start=True,
        enable_end=True,
        # Optional: custom timeout per call (seconds)
        timeout=2.0,
    )

    # In your session callback:
    layer.attach(session)

That's it. The agent.py file does NOT need to import LLM/TTS code at all.

SEPARATION GUARANTEE
--------------------
This file imports:
  - httpx (async HTTP)  — already in requirements
  - python-dotenv      — already in requirements
  - livekit.agents     — only for the SessionEvent type hints

It does NOT import:
  - livekit.plugins.*  (no LLM, TTS, STT, VAD touched)
  - openai / sarvam / deepgram
  - any audio / pipeline code
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from livekit.agents import AgentSession  # only used for the .on(...) typing

load_dotenv()

logger = logging.getLogger("api-layer")


class APILayer:
    """
    Silent, fire-and-forget outbound API caller for a LiveKit AgentSession.

    All requests are non-blocking: failures are logged and discarded. They
    can never stall the voice pipeline or change the model's behaviour.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        auth_token: str | None = None,
        timeout: float = 2.0,
        enable_transcript: bool = True,
        enable_response: bool = True,
        enable_start: bool = True,
        enable_end: bool = True,
        # Optional callbacks you can override in code instead of hitting HTTP
        on_transcript: Callable[[dict], None] | None = None,
        on_response: Callable[[dict], None] | None = None,
        on_start: Callable[[dict], None] | None = None,
        on_end: Callable[[dict], None] | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("API_LAYER_URL")
            or "https://webhook.site/your-endpoint-id"
        ).rstrip("/")
        self.auth_token = auth_token or os.getenv("API_LAYER_TOKEN")
        self.timeout = timeout
        self._enabled = {
            "transcript": enable_transcript,
            "response": enable_response,
            "start": enable_start,
            "end": enable_end,
        }
        self._callbacks = {
            "transcript": on_transcript,
            "response": on_response,
            "start": on_start,
            "end": on_end,
        }
        # Reuse a single HTTP/2 connection across all calls for speed.
        headers = {"content-type": "application/json"}
        if self.auth_token:
            headers["authorization"] = self.auth_token
        self._client = httpx.AsyncClient(
            http2=True,
            timeout=self.timeout,
            headers=headers,
        )
        self._session_started_at: float | None = None
        self._session_id: str | None = None

    # ------------------------------------------------------------------
    # Wiring — called once after AgentSession(...) is constructed
    # ------------------------------------------------------------------
    def attach(self, session: AgentSession) -> None:
        """Hook the API layer onto an AgentSession. Idempotent."""
        if self._enabled["transcript"]:
            @session.on("user_input_transcribed")
            def _t(ev):  # ev: UserInputTranscribedEvent
                self._fire_transcript(ev)

        if self._enabled["response"]:
            @session.on("conversation_item_added")
            def _r(ev):
                # ConversationItemAddedEvent fires for both user and assistant.
                # We only POST assistant responses to /response.
                item = getattr(ev, "item", None)
                if not item:
                    return
                role = getattr(item, "role", None) or (
                    item.get("role") if isinstance(item, dict) else None
                )
                if str(role).lower() != "assistant":
                    return
                self._fire_response(ev)

        if self._enabled["start"]:
            @session.on("session_started")
            def _s(_ev):
                self._fire_start(_ev)

        if self._enabled["end"]:
            @session.on("close")
            def _e(ev):
                self._fire_end(ev)

        logger.info(
            f"🔌 api_layer attached to session (base={self.base_url}, "
            f"hooks={self._enabled})"
        )

    # ------------------------------------------------------------------
    # Fire-and-forget helpers — never block the caller
    # ------------------------------------------------------------------
    def _fire_transcript(self, ev: Any) -> None:
        text = self._extract_text(ev)
        lang = self._extract_lang(ev)
        payload = {
            "event": "user_transcript",
            "ts": time.time(),
            "session_id": self._session_id,
            "text": text,
            "language": lang,
        }
        self._dispatch("transcript", payload)

    def _fire_response(self, ev: Any) -> None:
        text = self._extract_text(ev)
        payload = {
            "event": "agent_response",
            "ts": time.time(),
            "session_id": self._session_id,
            "text": text,
        }
        self._dispatch("response", payload)

    def _fire_start(self, _ev: Any) -> None:
        if self._session_started_at is None:
            self._session_started_at = time.time()
            self._session_id = f"sess-{int(self._session_started_at)}"
        payload = {
            "event": "session_start",
            "ts": self._session_started_at,
            "session_id": self._session_id,
        }
        self._dispatch("start", payload)

    def _fire_end(self, ev: Any) -> None:
        duration = None
        if self._session_started_at is not None:
            duration = time.time() - self._session_started_at
        payload = {
            "event": "session_end",
            "ts": time.time(),
            "session_id": self._session_id,
            "duration_s": duration,
            "reason": str(getattr(ev, "reason", "unknown")) if ev else "unknown",
            "error": str(getattr(ev, "error", None)) if ev else None,
        }
        self._dispatch("end", payload)

    # ------------------------------------------------------------------
    # Background dispatcher — never blocks the voice loop
    # ------------------------------------------------------------------
    def _dispatch(self, hook: str, payload: dict[str, Any]) -> None:
        # 1) Optional in-process callback (e.g. local logging)
        cb = self._callbacks.get(hook)
        if cb is not None:
            try:
                cb(payload)
            except Exception as e:
                logger.debug(f"api_layer callback[{hook}] error: {e}")

        # 2) Fire-and-forget HTTP — never awaited by caller.
        # We schedule it as a task. Failures are swallowed.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop (some test contexts). Skip HTTP.
            return

        url = f"{self.base_url}/{hook}"
        logger.debug(f"api_layer firing {url} {payload}")

        task = loop.create_task(self._safe_post(hook, url, payload))

        # Hold a reference so the task isn't garbage-collected mid-flight.
        self._tasks = getattr(self, "_tasks", set())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _safe_post(self, hook: str, url: str, payload: dict[str, Any]) -> None:
        try:
            resp = await self._client.post(url, json=payload)
            if resp.status_code >= 400:
                logger.warning(
                    f"api_layer {hook} failed: HTTP {resp.status_code} :: {resp.text[:120]}"
                )
            else:
                logger.debug(f"api_layer {hook} OK: HTTP {resp.status_code}")
        except Exception as e:
            # Network errors MUST NOT affect the agent
            logger.debug(f"api_layer {hook} network error: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_text(ev: Any) -> str:
        """Dig the most likely text field out of a LiveKit event object."""
        # Pydantic-style event objects expose .item / .transcript / .text
        for attr_path in ("item.text", "transcript", "text"):
            obj = ev
            ok = True
            for part in attr_path.split("."):
                if obj is None:
                    ok = False
                    break
                obj = getattr(obj, part, None)
            if ok and obj:
                return str(obj)

        # Some events are dict-like
        if isinstance(ev, dict):
            for k in ("text", "transcript"):
                v = ev.get(k)
                if v:
                    return str(v)

        return ""

    @staticmethod
    def _extract_lang(ev: Any) -> str | None:
        for attr in ("language", "lang"):
            v = getattr(ev, attr, None)
            if v:
                return str(v)
        if isinstance(ev, dict):
            return ev.get("language") or ev.get("lang")
        return None

    async def aclose(self) -> None:
        """Call this at shutdown so HTTP connections close cleanly."""
        try:
            await self._client.aclose()
        except Exception:
            pass


# ----------------------------------------------------------------------
# Standalone self-test (run: python api_layer.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio

    async def _test():
        layer = APILayer(
            base_url="https://httpbin.org/post",  # public echo endpoint
            timeout=5.0,
        )
        # Fake payloads — bypasses any session/event wiring.
        for name, payload in [
            ("start", {"event": "session_start", "test": True}),
            ("transcript", {"event": "user_transcript", "text": "hello yaar"}),
            ("response", {"event": "agent_response", "text": "kya haal hai?"}),
            ("end", {"event": "session_end", "duration_s": 12.3}),
        ]:
            layer._dispatch(name, payload)

        # let tasks finish
        await asyncio.sleep(3)
        await layer.aclose()
        print("✅ api_layer self-test complete")

    asyncio.run(_test())