"""
sheets_writer.py — Google Sheets append-only writer for lead pipelines
=====================================================================

Authenticates with a Google Service Account (JSON key on disk) and exposes
one method: append_rows(spreadsheet_id, sheet_name, rows) -> int.

Behavior:
  - Auto-creates the sheet tab if missing.
  - On first write to a tab, writes a header row from the union of row keys.
  - Subsequent writes append rows only — never overwrites existing data.
  - Returns the number of rows actually appended.

Required env:
  GOOGLE_SERVICE_ACCOUNT_JSON_PATH  path to the service-account JSON key file
                                    (default: ./secrets/google-sa.json)

Notes:
  - The service account's email must be invited to the target spreadsheet
    as an Editor. The script will tell you the email at first run.
  - We use gspread (Pythonic wrapper) on top of google-auth — no raw API
    boilerplate.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import gspread
from google.oauth2.service_account import Credentials

logger = logging.getLogger("sheets-writer")

_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]


class SheetsWriter:
    """Thin append-only wrapper around gspread."""

    def __init__(self, json_path: str | None = None) -> None:
        path = json_path or os.getenv(
            "GOOGLE_SERVICE_ACCOUNT_JSON_PATH", "./secrets/google-sa.json"
        )
        self._path = Path(path).expanduser().resolve()
        if not self._path.is_file():
            raise FileNotFoundError(
                f"Google service account JSON not found at {self._path}. "
                "Set GOOGLE_SERVICE_ACCOUNT_JSON_PATH in .env."
            )
        creds = Credentials.from_service_account_file(str(self._path), scopes=_SCOPES)
        self._client = gspread.authorize(creds)
        # Surface the SA email once so the user knows who to invite to the sheet.
        try:
            sa_email = creds.service_account_email
        except Exception:  # noqa: BLE001
            sa_email = "<unknown — check JSON>"
        logger.info(f"📊 SheetsWriter ready (service account: {sa_email})")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def append_rows(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        rows: list[dict[str, Any]],
    ) -> int:
        """Append a list of dicts as new rows. Returns count appended.

        - Creates the sheet tab if it doesn't exist.
        - Writes a header row on first use (union of all row keys, sorted).
        - Skips rows whose keys don't match the header — values for missing
          keys are blank, extra keys are ignored.
        """
        if not rows:
            return 0

        sh = self._client.open_by_key(spreadsheet_id)
        try:
            ws = sh.worksheet(sheet_name)
        except gspread.WorksheetNotFound:
            ws = sh.add_worksheet(title=sheet_name, rows=1000, cols=max(10, len(rows[0])))

        existing = ws.get_all_values()
        if not existing:
            # First write — establish header from union of row keys.
            header = sorted({k for r in rows for k in r.keys()})
            ws.append_row(header)
        else:
            header = existing[0]

        # Build rows in header order; blank for missing keys; stringify.
        out: list[list[str]] = []
        for r in rows:
            out.append([str(r.get(k, "")) for k in header])
        ws.append_rows(out, value_input_option="USER_ENTERED")
        logger.info(f"📊 Appended {len(out)} rows to '{sheet_name}'")
        return len(out)


__all__ = ["SheetsWriter"]
