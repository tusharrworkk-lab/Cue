"""
obc_api.py — REST API for the OBC Central Certificate application form
=======================================================================

Exposes the OBC_CENTRAL.pdf form so the Bulbul voice agent can answer
questions about it and trigger a download by voice.

Endpoints
---------
GET  /obc/health
    Liveness probe.

GET  /obc/form-info
    Returns the full list of sections with one-line summaries each.
    Use this when the agent doesn't know what to ask, or to dump
    everything in one shot.

GET  /obc/form-info/{section}
    Returns the detailed summary for ONE section. Sections are
    stable slugs (see SECTION_INDEX below).

GET  /obc/download
    Returns a public URL the caller can use to download the PDF.
    The agent reads the URL aloud (or surfaces it in chat).

GET  /obc/download/file
    Streams the raw PDF bytes (the actual download).

Run
---
    uvicorn obc_api:app --host 0.0.0.0 --port 8001

Environment
-----------
    OBC_PDF_PATH        absolute path to OBC_CENTRAL.pdf
                        (defaults to ./OBC_CENTRAL.pdf next to this file)
    OBC_PUBLIC_BASE_URL public base URL where this server is reachable
                        (defaults to http://localhost:8001)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
logger = logging.getLogger("obc-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

PDF_PATH = Path(os.getenv("OBC_PDF_PATH") or (Path(__file__).parent / "OBC_CENTRAL.pdf")).resolve()
PUBLIC_BASE_URL = (os.getenv("OBC_PUBLIC_BASE_URL") or "http://localhost:8001").rstrip("/")

if not PDF_PATH.is_file():
    logger.warning(f"OBC PDF not found at {PDF_PATH}. /obc/download will return 503.")


# ---------------------------------------------------------------------------
# Section index — hand-built from OBC_CENTRAL.pdf (5 pages, Annexure B-1).
# Each entry has: slug, hindi_title, english_summary, fields.
# These are what the voice agent picks from when answering user questions.
# ---------------------------------------------------------------------------
SECTION_INDEX: list[dict[str, Any]] = [
    {
        "slug": "personal",
        "hindi_title": "व्यक्तिगत जानकारी",
        "english_title": "Personal Information",
        "summary": "आवेदक का पूरा नाम, जन्म तिथि, पिता/पति का पूरा नाम, लिंग, धर्म और मोबाइल नंबर।",
        "fields": [
            "पूरा नाम (Full name)",
            "जन्म तिथि (Date of birth)",
            "पिता/पति का पूरा नाम (Father / husband's full name)",
            "लिंग — पुरुष / महिला / अन्य (Gender)",
            "धर्म (Religion)",
            "मोबाइल नंबर (Mobile number)",
        ],
    },
    {
        "slug": "caste",
        "hindi_title": "जाति / श्रेणी",
        "english_title": "Caste / Category",
        "summary": "क्या आप या परिवार राजस्थान की मूल निवासी जाति से है। यदि नहीं, तो मूल राज्य, जिला और तहसील भरें।",
        "fields": [
            "क्या मूल निवासी जाति से हैं — हाँ / नहीं",
            "यदि नहीं: मूल राज्य, जिला, तहसील, गाँव",
        ],
    },
    {
        "slug": "migration",
        "hindi_title": "प्रवासन / अन्य राज्य",
        "english_title": "Migration from other state",
        "summary": "यदि आवेदक मूल राज्य राजस्थान से अन्य राज्य में रोज़गार, शिक्षा या अन्य कारण से गया है — उस राज्य, जिला, तहसील का विवरण।",
        "fields": [
            "क्या अन्य राज्य में गए हैं — हाँ / नहीं",
            "यदि हाँ: राज्य, जिला, तहसील, गाँव और कारण (रोज़गार / शिक्षा / अन्य)",
        ],
    },
    {
        "slug": "family",
        "hindi_title": "परिवार के सदस्यों का विवरण",
        "english_title": "Family members",
        "summary": "पिता, माता, पति/पत्नी का विवरण — नाम, सरकारी नौकरी की स्थिति, संस्थागत सदस्यता, जीवित सदस्यों की संख्या।",
        "fields": [
            "पिता — नाम, सरकारी नौकरी (पद/विभाग), संस्था का नाम",
            "माता — नाम, सरकारी नौकरी, संस्था का नाम",
            "पति/पत्नी — नाम, सरकारी नौकरी, संस्था का नाम",
            "जीवित बहन/भाई की संख्या",
            "सेवानिवृत्त / दिवंगत सदस्यों का विवरण",
        ],
    },
    {
        "slug": "occupation",
        "hindi_title": "व्यवसाय / रोज़गार",
        "english_title": "Occupation / Employment",
        "summary": "आवेदक और परिवार के सदस्यों का व्यवसाय — सरकारी नौकरी, निजी नौकरी, कृषि, व्यापार, अन्य।",
        "fields": [
            "मुख्य व्यवसाय",
            "सरकारी सेवा में हैं — हाँ / नहीं (यदि हाँ तो पद और विभाग)",
            "क्या नियमित / संविदा / अनुबंध पर हैं",
        ],
    },
    {
        "slug": "land",
        "hindi_title": "कृषि भूमि का विवरण",
        "english_title": "Agricultural land",
        "summary": "कृषि भूमि — कुल रकबा, सिंचित / असिंचित भूमि, भूमि का प्रकार, स्थान, मालिकाना हक।",
        "fields": [
            "कुल कृषि भूमि (हेक्टेयर / बीघा में)",
            "सिंचित भूमि का रकबा",
            "असिंचित भूमि का रकबा",
            "भूमि का स्थान — ग्राम, तहसील, जिला",
            "भूमि मालिक का नाम",
        ],
    },
    {
        "slug": "house",
        "hindi_title": "मकान / आवासीय स्थान",
        "english_title": "House / residence",
        "summary": "शहरी क्षेत्र या शहरी कॉलोनी में स्थित मकान या भूखंड का विवरण — स्वामित्व, उपयोग का उद्देश्य।",
        "fields": [
            "मकान का स्वामित्व — अपना / किराए का",
            "मकान का कुल क्षेत्रफल",
            "उपयोग — निवास / व्यापार / किराए पर",
        ],
    },
    {
        "slug": "income",
        "hindi_title": "आय / वार्षिक आय",
        "english_title": "Annual income",
        "summary": "सभी स्रोतों से वार्षिक आय — खेती, नौकरी, व्यापार, अन्य।",
        "fields": [
            "सभी स्रोतों से कुल वार्षिक आय (रुपयों में)",
            "कृषि से आय",
            "नौकरी / व्यापार से आय",
            "अन्य स्रोतों से आय",
        ],
    },
    {
        "slug": "declaration",
        "hindi_title": "घोषणा",
        "english_title": "Declaration",
        "summary": "आवेदक घोषित करता है कि ऊपर दी गई सभी जानकारी सही है और किसी अन्य पिछड़ा वर्ग के लिए आवेदन नहीं किया है।",
        "fields": [
            "हस्ताक्षर (Signature)",
            "स्थान (Place)",
            "तारीख (Date)",
        ],
    },
    {
        "slug": "affidavit",
        "hindi_title": "शपथ पत्र (Affidavit)",
        "english_title": "Affidavit",
        "summary": "न्यायिक शपथ पत्र — आवेदक शपथ लेता है कि सूचना सत्य है। सक्षम प्राधिकारी (तहसीलदार / नोटरी / कार्यपालक मजिस्ट्रेट) के समक्ष सत्यापित कराना होता है।",
        "fields": [
            "न्यायिक शपथ पत्र — ₹10 स्टैम्प पेपर पर",
            "अधिकृत प्राधिकारी के हस्ताक्षर और सील",
            "सत्यापन की तारीख",
        ],
    },
    {
        "slug": "witnesses",
        "hindi_title": "गवाह / पहचानकर्ता",
        "english_title": "Witnesses / Identifiers",
        "summary": "दो गवाह — जो आवेदक की पहचान और जाति की जानकारी देते हैं। राजपत्रित अधिकारी, ग्राम पटवारी, या सरपंच द्वारा सत्यापित।",
        "fields": [
            "गवाह 1 — नाम, पता, पहचान संख्या",
            "गवाह 2 — नाम, पता, पहचान संख्या",
            "सत्यापनकर्ता अधिकारी का नाम और पद",
        ],
    },
]


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class SectionSummary(BaseModel):
    slug: str
    hindi_title: str
    english_title: str
    summary: str
    fields: list[str]


class FormInfo(BaseModel):
    form_name: str
    annexure: str
    total_sections: int
    language: str = "hi"
    sections: list[SectionSummary]


class DownloadLink(BaseModel):
    filename: str
    url: str
    size_bytes: int
    content_type: str = "application/pdf"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="OBC Form API",
    description="Form info + PDF download endpoints for the Bulbul voice agent.",
    version="1.0.0",
)


@app.get("/obc/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "pdf_path": str(PDF_PATH),
        "pdf_exists": PDF_PATH.is_file(),
        "sections": len(SECTION_INDEX),
    }


@app.get("/obc/form-info", response_model=FormInfo)
def get_form_info() -> FormInfo:
    """Full section index — one entry per topic in the form."""
    return FormInfo(
        form_name="अन्य पिछड़ा वर्ग (OBC) — केन्द्रीय प्रमाण पत्र हेतु आवेदन पत्र",
        annexure="Annexure B-1",
        total_sections=len(SECTION_INDEX),
        sections=[SectionSummary(**s) for s in SECTION_INDEX],
    )


@app.get("/obc/form-info/{section_slug}", response_model=SectionSummary)
def get_section(section_slug: str) -> SectionSummary:
    """Detail for one section (slug from /obc/form-info)."""
    for s in SECTION_INDEX:
        if s["slug"] == section_slug.lower():
            return SectionSummary(**s)
    raise HTTPException(
        status_code=404,
        detail={
            "error": "section_not_found",
            "slug": section_slug,
            "available": [s["slug"] for s in SECTION_INDEX],
        },
    )


@app.get("/obc/download", response_model=DownloadLink)
def get_download_link() -> DownloadLink:
    """Public URL the agent reads aloud."""
    if not PDF_PATH.is_file():
        raise HTTPException(status_code=503, detail="PDF file not available on server")
    size = PDF_PATH.stat().st_size
    return DownloadLink(
        filename=PDF_PATH.name,
        url=f"{PUBLIC_BASE_URL}/obc/download/file",
        size_bytes=size,
    )


@app.get("/obc/download/file")
def download_file() -> FileResponse:
    """Raw PDF bytes."""
    if not PDF_PATH.is_file():
        raise HTTPException(status_code=503, detail="PDF file not available on server")
    return FileResponse(
        path=str(PDF_PATH),
        media_type="application/pdf",
        filename=PDF_PATH.name,
        headers={"Content-Disposition": f'attachment; filename="{PDF_PATH.name}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")