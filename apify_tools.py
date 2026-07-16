"""
apify_tools.py — LiveKit function_tools that wrap Apify scrapers
================================================================

Three voice-friendly tools, all backed by Apify's run-sync-get-dataset-items
endpoints (sync; one POST, one response, no polling):

  google_maps_scraper(industry, location, max_places, spreadsheet_id, sheet_name)
      -> runs the Compass Google Places crawler and pipes results to Sheets.

  yellowpages_scraper(search, location, max_items, spreadsheet_id, sheet_name)
      -> runs the Trudax Yellow Pages US scraper and pipes results to Sheets.

  google_dork_scraper(queries, pages_per_query, spreadsheet_id, sheet_name)
      -> runs a generic Google-dorking actor and pipes results to Sheets.

Each tool:
  - Accepts ONLY voice-friendly args (industry, location, etc.) — never the
    raw Apify input schema. The tool fills in sensible defaults.
  - POSTs to the actor's run-sync-get-dataset-items URL with APIFY_TOKEN
    from env. Reads JSON back synchronously.
  - Pushes every returned row verbatim into the target Google Sheet.
  - Returns a SHORT human-readable summary string the agent can speak.
  - Never raises; on any error returns a polite "couldn't fetch leads"
    string so the voice loop survives.

Env required:
  APIFY_TOKEN                  Apify API token (https://console.apify.com/account/integrations)
  DEFAULT_SPREADSHEET_ID       Spreadsheet ID (from the sheet URL).
  DEFAULT_SHEET_NAME           (optional) tab name to write into. Default: "leads".
"""
from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from livekit.agents.llm import function_tool

from sheets_writer import SheetsWriter

load_dotenv()
logger = logging.getLogger("apify-tools")

APIFY_TOKEN = os.getenv("APIFY_API_KEY") or os.getenv("APIFY_TOKEN")
APIFY_BASE = "https://api.apify.com/v2"

DEFAULT_SPREADSHEET_ID = os.getenv("DEFAULT_SPREADSHEET_ID", "")
DEFAULT_SHEET_NAME = os.getenv("DEFAULT_SHEET_NAME", "leads")

# Reuse one HTTP client across calls (HTTP/2 + keep-alive).
_http: httpx.Client | None = None


def _client() -> httpx.Client:
    global _http
    if _http is None:
        _http = httpx.Client(timeout=120.0, http2=False)  # sync POSTs; Apify rarely needs http2
    return _http


def _check_token() -> str | None:
    if not APIFY_TOKEN:
        return (
            "Apify token missing — add APIFY_API_KEY (or APIFY_TOKEN) to .env. "
            "Get one at https://console.apify.com/account/integrations."
        )
    return None


def _check_sheet() -> tuple[str | None, str | None]:
    if not DEFAULT_SPREADSHEET_ID:
        return (
            None,
            "Default spreadsheet ID missing — set DEFAULT_SPREADSHEET_ID in .env "
            "(it's the long ID in the middle of the Google Sheet URL).",
        )
    return DEFAULT_SPREADSHEET_ID, None


def _post_actor(actor_id: str, body: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    """POST to /v2/actors/{actor_id}/run-sync-get-dataset-items?token=...

    Returns (items, error). On success, items is the parsed JSON array
    (Apify returns an array directly for run-sync-get-dataset-items).
    """
    err = _check_token()
    if err:
        return None, err

    url = f"{APIFY_BASE}/actors/{actor_id}/run-sync-get-dataset-items"
    try:
        r = _client().post(url, params={"token": APIFY_TOKEN}, json=body)
        if r.status_code >= 400:
            return None, f"Apify returned HTTP {r.status_code}: {r.text[:200]}"
        data = r.json()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Apify call to {actor_id} failed: {e}")
        return None, f"Apify call failed: {type(e).__name__}: {e}"

    # Apify sync datasets usually return an array. Some actors wrap in
    # { "items": [...] } — handle both.
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict):
        for key in ("items", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key], None
        # If it's a single object, wrap it so the writer still does something useful.
        return [data], None
    return [], None


def _push_to_sheet(rows: list[dict[str, Any]], sheet_name: str) -> str:
    """Push rows to the default sheet. Returns a short status string for the agent."""
    if not rows:
        return "Apify returned no results — nothing to add to the sheet."

    spreadsheet_id, err = _check_sheet()
    if err:
        return err

    try:
        writer = SheetsWriter()
        n = writer.append_rows(spreadsheet_id, sheet_name, rows)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Sheet write failed: {e}")
        return f"Leads fetched ({len(rows)} rows) but sheet write failed: {e}"

    return f"Done — {n} new rows added to '{sheet_name}'."


# ---------------------------------------------------------------------------
# Tool 1 — Google Maps Scraper (compass/crawler-google-places)
# ---------------------------------------------------------------------------
@function_tool
async def google_maps_scraper(
    industry: str,
    location: str,
    spreadsheet_id: str = "",
    sheet_name: str = "",
    max_places: int = 50,
    scrape_contacts: bool = True,
) -> str:
    """Scrape Google Maps for businesses matching an industry + location.

    Call silently when the user asks for local business leads, e.g.
    "find me logistics companies in Mississippi", "give me dentists in
    Los Angeles", "pull SaaS startups in Bangalore". After it returns,
    speak the result summary naturally — never URLs or row IDs.

    Args:
        industry: The type of business to search for, e.g. "Logistics",
            "Dentist", "SaaS startup", "Restaurant". Used as the search
            term inside Google Maps.
        location: Where to search, e.g. "Mississippi, USA",
            "Los Angeles", "Bangalore, India".
        spreadsheet_id: Google Sheet ID to write rows into. Defaults to
            DEFAULT_SPREADSHEET_ID from .env if blank.
        sheet_name: Tab name inside the sheet. Defaults to "leads".
        max_places: Cap on results (1-200). Default 50.
        scrape_contacts: If True, also fetch phone/email/website for each
            place. Default True.
    """
    body = {
        "enableCompetitorAnalysis": False,
        "includeWebResults": False,
        "language": "en",
        "locationQuery": location,
        "maxCrawledPlacesPerSearch": max(1, min(max_places, 200)),
        "maxImages": 0,
        "maximumLeadsEnrichmentRecords": 0,
        "scrapeContacts": scrape_contacts,
        "scrapeDirectories": False,
        "scrapeImageAuthors": False,
        "scrapeOrderOnline": False,
        "scrapePlaceDetailPage": False,
        "scrapeReviewsPersonalData": True,
        "scrapeSocialMediaProfiles": {
            "facebooks": False,
            "instagrams": False,
            "tiktoks": False,
            "twitters": False,
            "youtubes": False,
        },
        "scrapeTableReservationProvider": False,
        "searchStringsArray": [industry],
        "skipClosedPlaces": False,
        "verifyLeadsEnrichmentEmails": False,
    }
    items, err = _post_actor("compass~crawler-google-places", body)
    if err:
        return err
    return _push_to_sheet(items, sheet_name or DEFAULT_SHEET_NAME)


# ---------------------------------------------------------------------------
# Tool 2 — Yellow Pages Scraper (trudax/yellow-pages-us-scraper)
# ---------------------------------------------------------------------------
@function_tool
async def yellowpages_scraper(
    search: str,
    location: str,
    spreadsheet_id: str = "",
    sheet_name: str = "",
    max_items: int = 25,
) -> str:
    """Scrape Yellow Pages US for businesses matching a category + location.

    Call silently when the user asks for US-local business leads and Google
    Maps isn't the right source — e.g. "find dentists in Los Angeles",
    "plumbers near Chicago", "lawyers in New York". Speak the result
    summary naturally after it returns.

    Args:
        search: Category or search term, e.g. "Dentist", "Plumber", "Lawyer".
        location: US city or region, e.g. "Los Angeles", "Chicago, IL".
        spreadsheet_id: Google Sheet ID. Defaults to DEFAULT_SPREADSHEET_ID.
        sheet_name: Tab name. Defaults to "leads".
        max_items: Cap on results (1-200). Default 25.
    """
    body = {
        "debugMode": False,
        "location": location,
        "maxItems": max(1, min(max_items, 200)),
        "search": search,
    }
    items, err = _post_actor("trudax~yellow-pages-us-scraper", body)
    if err:
        return err
    return _push_to_sheet(items, sheet_name or DEFAULT_SHEET_NAME)


# ---------------------------------------------------------------------------
# Tool 3 — Google Dork Scraper (generic dorking actor)
#
# Default actor: valig/google-search-scraper (forgiving input, returns
# organic search results as JSON rows). Swap the actor ID constant below
# if you have a preferred dork actor.
# ---------------------------------------------------------------------------
_GOOGLE_DORK_ACTOR = os.getenv("GOOGLE_DORK_ACTOR_ID", "valig/google-search-scraper")


@function_tool
async def google_dork_scraper(
    queries: list[str],
    spreadsheet_id: str = "",
    sheet_name: str = "",
    pages_per_query: int = 1,
) -> str:
    """Run Google dorking queries and dump organic results to Sheets.

    Use this when the user wants to mine Google for lead signals —
    e.g. site-specific search strings, exposed documents, contact
    pages, competitor mentions. Examples:
        - queries=["site:linkedin.com \"CTO\" \"fintech\" \"India\""]
        - queries=["intitle:\"careers\" \"data engineer\" site:greenhouse.io"]
        - queries=["inurl:contact filetype:pdf \"SaaS startup\""]

    Speak a short summary naturally after the call returns.

    Args:
        queries: List of Google dork query strings. Each becomes one search.
        spreadsheet_id: Google Sheet ID. Defaults to DEFAULT_SPREADSHEET_ID.
        sheet_name: Tab name. Defaults to "leads".
        pages_per_query: How many pages of results per query (1-5).
    """
    if not queries:
        return "No queries supplied — give me at least one dork string."

    body = {
        "queries": queries,
        "maxPagesPerQuery": max(1, min(pages_per_query, 5)),
        "resultsPerPage": 10,
        "language": "en",
    }
    items, err = _post_actor(_GOOGLE_DORK_ACTOR, body)
    if err:
        return err
    return _push_to_sheet(items, sheet_name or DEFAULT_SHEET_NAME)


# Convenience export — `from apify_tools import LEAD_TOOLS`
LEAD_TOOLS = [google_maps_scraper, yellowpages_scraper, google_dork_scraper]
