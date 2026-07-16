"""
email_lookup.py — Look up email context + importance from a reference sheet
============================================================================

Used by the voice agent to answer questions like:
  - "Is alice@acme.com important?"
  - "Look up this email and tell me their priority"
  - "What's the context for ceo@startup.io"

The reference sheet (shared by you with the same service account that
writes leads) is expected to have:
  - One row per email (or per person — see EMAIL_LOOKUP_MATCH_BY below)
  - An explicit importance column (priority / tier / score / etc.)
  - Any number of context columns (role, company, notes, tags...)

Behavior:
  - Caches the full sheet in memory after the first read (TTL = 5 min) so
    repeated lookups in the same conversation don't re-hit Google.
  - Returns a SHORT human-readable string for the agent to speak. Never
    raises; on error returns a polite "couldn't fetch that" string.

Required env:
  EMAIL_LOOKUP_SHEET_ID          spreadsheet ID (same as your leads sheet,
                                 or different — your call)
  EMAIL_LOOKUP_SHEET_NAME        tab name, e.g. "emails" (default: "emails")
  EMAIL_LOOKUP_IMPORTANCE_COLUMN column header that holds the importance
                                 signal, e.g. "priority" / "tier" / "score"
                                 (default: "priority")
  EMAIL_LOOKUP_MATCH_BY          column header whose value we match against
                                 the email argument (default: "email")

Optional:
  EMAIL_LOOKUP_TTL_SECONDS       cache TTL (default: 300)
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from livekit.agents.llm import function_tool

from sheets_writer import SheetsWriter

load_dotenv()
logger = logging.getLogger("email-lookup")

SHEET_ID = os.getenv("EMAIL_LOOKUP_SHEET_ID", "")
SHEET_NAME = os.getenv("EMAIL_LOOKUP_SHEET_NAME", "emails")
IMPORTANCE_COL = os.getenv("EMAIL_LOOKUP_IMPORTANCE_COLUMN", "priority")
MATCH_BY = os.getenv("EMAIL_LOOKUP_MATCH_BY", "email")
TTL = int(os.getenv("EMAIL_LOOKUP_TTL_SECONDS", "300"))

# Simple in-memory cache: (fetched_at, [rows])
_cache: dict[str, Any] = {"fetched_at": 0.0, "rows": []}


def _normalize_email(s: str) -> str:
    return (s or "").strip().lower()


def _load_rows() -> list[dict[str, Any]] | str:
    """Returns rows on success, or an error string on failure."""
    if not SHEET_ID:
        return "Email lookup sheet not configured — set EMAIL_LOOKUP_SHEET_ID in .env."

    now = time.time()
    if _cache["rows"] and (now - _cache["fetched_at"]) < TTL:
        return _cache["rows"]

    try:
        writer = SheetsWriter()
        sh = writer._client.open_by_key(SHEET_ID)  # noqa: SLF001 — internal access is fine here
        try:
            ws = sh.worksheet(SHEET_NAME)
        except Exception:  # noqa: BLE001
            return f"Email lookup tab '{SHEET_NAME}' not found in the sheet."
        values = ws.get_all_values()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Email lookup failed: {e}")
        return f"Couldn't read the email lookup sheet: {e}"

    if not values:
        return []

    header = values[0]
    rows = []
    for row in values[1:]:
        # Pad row to header length, drop trailing blanks.
        padded = list(row) + [""] * (len(header) - len(row))
        rows.append({h: padded[i] for i, h in enumerate(header)})

    _cache["fetched_at"] = now
    _cache["rows"] = rows
    logger.info(f"📇 Email lookup: loaded {len(rows)} rows from '{SHEET_NAME}'")
    return rows


def _format_match(email: str, row: dict[str, Any]) -> str:
    """Format one matching row into a speakable summary string."""
    importance = row.get(IMPORTANCE_COL, "").strip() or "unspecified"

    # Pick a few useful context fields to include — fall back gracefully
    # if any of them are missing in this particular sheet.
    candidates = [
        ("name", "name"),
        ("company", "company"),
        ("role", "role"),
        ("title", "title"),
        ("notes", "notes"),
        ("context", "context"),
        ("tags", "tags"),
    ]
    bits: list[str] = [f"email {email}"]
    for header, label in candidates:
        v = row.get(header, "").strip()
        if v:
            bits.append(f"{label}: {v}")
    bits.append(f"importance: {importance}")

    return "Found — " + "; ".join(bits) + "."


@function_tool
async def lookup_email_context(email: str) -> str:
    """Look up an email in the reference sheet and report its context + importance.

    Call silently when the user asks about a specific email's importance,
    context, notes, or priority — e.g. "is alice@acme.com important?",
    "look up this email", "what's the priority for ceo@startup.io",
    "give me the context for this lead's email". Speak the result naturally
    on the next turn — never speak sheet IDs, column names, or URLs.

    Args:
        email: The email address to look up (case-insensitive).
    """
    needle = _normalize_email(email)
    if not needle or "@" not in needle:
        return "That doesn't look like an email — give me a real address to look up."

    loaded = _load_rows()
    if isinstance(loaded, str):
        return loaded  # error string

    matches = [r for r in loaded if _normalize_email(r.get(MATCH_BY, "")) == needle]
    if not matches:
        return f"No record found for {email} in the lookup sheet."

    if len(matches) == 1:
        return _format_match(email, matches[0])

    # Multiple rows for same email — summarize.
    importance_levels = sorted({m.get(IMPORTANCE_COL, "").strip() or "unspecified" for m in matches})
    return (
        f"Found {len(matches)} records for {email}. "
        f"Importance levels: {', '.join(importance_levels)}. "
        "Ask me about a specific record if you need more detail."
    )


__all__ = ["lookup_email_context"]
