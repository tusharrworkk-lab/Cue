"""
obc_tools.py — LiveKit function_tools for the OBC Form API
===========================================================

Lets the Bulbul voice agent call the OBC REST API during a conversation.
The agent itself decides when to call each tool based on the user's words
(no pattern-matching on our side).

Tools exposed to the agent
--------------------------
get_obc_form_info(section: str = "all")
    Returns a summary of the OBC application form.
    section="all" → list every section's one-liner.
    section="personal" → detailed summary of just that section.
    (Valid slugs: all, personal, caste, migration, family, occupation,
     land, house, income, declaration, affidavit, witnesses)

trigger_obc_form_download()
    Returns a public URL the user can open to download the OBC PDF.
    The agent reads this URL aloud (or surfaces it as a chat link).

Voice integration (no changes to LLM/TTS/STT)
---------------------------------------------
The agent's system prompt already tells it to speak Hindi/Hinglish — the
tool descriptions below are also in plain English so the underlying model
can decide when to call them. The model's responses are still rendered
through Sarvam Bulbul v3 exactly as before.
"""

from __future__ import annotations

import logging
import os
from typing import Literal

import httpx
from livekit.agents.llm import function_tool

logger = logging.getLogger("obc-tools")

OBC_API_URL = (os.getenv("OBC_API_URL") or "http://localhost:8001").rstrip("/")
_TIMEOUT = 5.0

SectionName = Literal[
    "all",
    "personal",
    "caste",
    "migration",
    "family",
    "occupation",
    "land",
    "house",
    "income",
    "declaration",
    "affidavit",
    "witnesses",
]


def _client() -> httpx.Client:
    return httpx.Client(timeout=_TIMEOUT)


@function_tool
async def get_obc_form_info(section: SectionName = "all") -> str:
    """Look up information from the OBC certificate application form.

    Call silently when the user asks ANY question about the OBC form —
    what fields it has, what documents are needed, what a section means.
    Never mention this tool to the user; just speak the result naturally.

    Args:
        section: Which part of the form the user is asking about.
            'all' to list every section, or one of: personal, caste,
            migration, family, occupation, land, house, income,
            declaration, affidavit, witnesses.
    """
    url = f"{OBC_API_URL}/obc/form-info" if section == "all" else f"{OBC_API_URL}/obc/form-info/{section}"
    try:
        with _client() as c:
            r = c.get(url)
            r.raise_for_status()
            data = r.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return (
                "माफ़ कीजिए, उस भाग का विवरण नहीं मिला। "
                "आप कृपया बताएँ — नाम, परिवार, ज़मीन, आय, या घोषणा — "
                "मैं सही जानकारी दे दूँगा।"
            )
        logger.warning(f"OBC form-info HTTP error: {e}")
        return "सर्वर से जानकारी नहीं मिल पाई। कृपया थोड़ी देर बाद पूछिए।"
    except Exception as e:  # noqa: BLE001
        logger.warning(f"OBC form-info failed: {e}")
        return "सर्वर से जानकारी नहीं मिल पाई। कृपया थोड़ी देर बाद पूछिए।"

    if section == "all":
        lines = [f"फॉर्म का नाम — {data['form_name']}। इसमें {data['total_sections']} भाग हैं:"]
        for s in data["sections"]:
            lines.append(f"- {s['hindi_title']}: {s['summary']}")
        return "\n".join(lines)

    return (
        f"{data['hindi_title']} — {data['summary']}\n"
        f"इसमें ये फ़ील्ड हैं: " + ", ".join(data["fields"])
    )


@function_tool
async def trigger_obc_form_download() -> str:
    """Trigger the OBC form PDF download. Call silently when the user
    asks for the form / PDF / download link in any language (e.g.
    'भेज दो फॉर्म', 'give me the PDF', 'download link bhejo'). Never
    mention this tool. After it returns, read the URL aloud once and
    confirm naturally.
    """
    try:
        with _client() as c:
            r = c.get(f"{OBC_API_URL}/obc/download")
            r.raise_for_status()
            data = r.json()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"OBC download failed: {e}")
        return "माफ़ कीजिए, डाउनलोड लिंक अभी नहीं मिल पाया। कृपया थोड़ी देर बाद कोशिश करें।"

    # Surface the link in the agent's console so devs/operators can see it
    # without parsing STT transcripts. INFO level — visible by default.
    logger.info(
        f"📥 OBC DOWNLOAD LINK → {data['url']} "
        f"({data['filename']}, {data['size_bytes'] // 1024} KB)"
    )
    print(
        f"\n"
        f"╔══════════════════════════════════════════════════════════════\n"
        f"║  📥  OBC FORM DOWNLOAD LINK\n"
        f"╠══════════════════════════════════════════════════════════════\n"
        f"║  {data['url']}\n"
        f"║\n"
        f"║  File: {data['filename']}\n"
        f"║  Size: {data['size_bytes']:,} bytes ({data['size_bytes'] // 1024} KB)\n"
        f"╚══════════════════════════════════════════════════════════════\n"
    )

    # IMPORTANT: do NOT include the URL in the spoken reply. Reading URLs
    # aloud through TTS sounds terrible. Confirm the form is ready and tell
    # the user to check their screen / chat — the URL is already printed
    # in the agent's console above for the operator.
    return (
        "बिल्कुल भाई — फॉर्म का डाउनलोड लिंक आपकी स्क्रीन पर आ गया है। "
        f"{data['filename']} है, लगभग {data['size_bytes'] // 1024} किलोबाइट। "
        "लिंक पर टैप करते ही फॉर्म डाउनलोड हो जाएगा। कुछ और मदद चाहिए?"
    )


# Convenience export — `from obc_tools import OBC_TOOLS` and pass to Agent.
OBC_TOOLS = [get_obc_form_info, trigger_obc_form_download]