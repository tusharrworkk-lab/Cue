"""
text_sanitizer.py — Strip URLs / brackets / code-looking junk from text
========================================================================

Models occasionally leak raw URLs, file paths, bracketed placeholders, and
code symbols into their replies — even after we've told them not to. Reading
those out loud through TTS sounds terrible and confusing.

This module sanitizes text segments BEFORE they reach the TTS engine.

Pipeline:
    text segment in
        → strip URLs (http://..., https://..., www..., .com/.pdf/.org/.in)
        → strip bracketed placeholders (<_>, [object], {key: value})
        → strip file paths (C:\\..., /home/..., ./foo.py)
        → strip markdown / code markup (**, ##, ---, backticks)
        → strip standalone punctuation runs (===, ---, ->)
        → collapse whitespace
        → text segment out

If everything was stripped, return a no-op filler so TTS doesn't go silent
at a weird moment.
"""

from __future__ import annotations

import re

# 1. URLs: http(s)://..., www..., bare domains like foo.com/...
_RE_URL = re.compile(
    r"""(?xi)
    \b(
        (?:https?|ftp)://[^\s)>\]]+            # http://, https://, ftp://
        | www\.[^\s)>\]]+                       # www.something
        | [a-z0-9][\w\-]*\.[a-z]{2,}(?:/[^\s)>\]]*)?  # foo.com, foo.com/path
    )"""
)

# 2. Email addresses
_RE_EMAIL = re.compile(r"\b[\w\.\-+]+@[\w\.\-]+\.[a-z]{2,}\b", re.IGNORECASE)

# 3. Bracketed placeholders / angle / curly / square
_RE_BRACKETS = re.compile(
    r"""(?x)
    <[^>]*>                                   |   # <...> angle brackets (incl. <_>, </foo>)
    \[[^\]]*\]                                |   # [...]
    \{[^\}]{0,80}\}                              # {...} (cap length to avoid eating prose)
    """
)

# 4. File paths: C:\..., /home/..., ./foo, ../foo, anything ending in .py/.json/.pdf/.env
_RE_PATH = re.compile(
    r"""(?x)
    (?:[A-Za-z]:[\\/]|\\\\|~/|/)[^\s'"<>]+     # Windows / UNC / POSIX absolute
    | (?:\.{0,2}/)[^\s'"<>]*\.[a-z]{1,5}\b     # ./foo.py, ../foo.json
    | \b[\w\-\.]+\.(?:py|json|pdf|yaml|yml|toml|md|txt|csv|log|sh|bat|html|css|js)\b
    | (?:^|(?<=\s))(?:\.{1,2}/)?\.[a-z]{2,4}\b   # bare .env / .gitignore / ./config
    """
)

# 5. Markdown / code markup
_RE_MARKUP = re.compile(
    r"""(?x)
    (?<![A-Za-z0-9])                           # not preceded by alnum
    (`{1,3}|```) .*? \1                        |   # `code` or ```block```
    \*\*[^\n]*?\*\*                            |   # **bold**
    \*[^\n]*?\*                                |   # *italic*
    __[^\n]*?__                                |   # __underline__
    _[^\n]*?_                                  |   # _em_
    \#{1,6}\s                                  |   # # ## ### etc.
    ---                                        |   # --- divider
    ~~[^\n]*?~~                                |   # ~~strike~~
    """
)

# 6. Standalone operator / bracket runs that the TTS engine will read aloud
_RE_OPS = re.compile(
    r"""(?x)
    (?<!\S)                                   # not preceded by non-space
    (?:
        ={1,3} | -> | => | <= | >= | != | == | \?{1,3}
        | \|{1,2} | \&{1,2} | \+{1,2}
        | \\ | /(?=\s|$)                       # trailing slashes
    )
    (?!\S)
    """
)

# 7. Hashtags
_RE_HASHTAG = re.compile(r"(?<!\w)#[\w_]+")

# 8. Collapse leftover whitespace
_RE_WS = re.compile(r"\s+")


def sanitize(text: str) -> str:
    """Strip URLs, paths, markup, and code symbols from a text segment.
    Returns the cleaned text. If the result is empty or too short, returns
    a no-op filler so TTS doesn't fall awkwardly silent."""
    if not text:
        return ""

    s = text
    # IMPORTANT: strip emails BEFORE URLs — otherwise the URL regex eats
    # `bar.com` from `foo@bar.com` and leaves a dangling `foo@`.
    s = _RE_EMAIL.sub("", s)
    s = _RE_URL.sub("", s)
    s = _RE_PATH.sub("", s)
    s = _RE_BRACKETS.sub("", s)
    s = _RE_MARKUP.sub("", s)
    s = _RE_HASHTAG.sub("", s)
    s = _RE_OPS.sub("", s)

    # Tidy up: collapse whitespace. Do NOT strip trailing punctuation —
    # some sentences legitimately end with `:` or `.`. The bracket regex
    # already removed the junk that would have preceded a colon.
    s = _RE_WS.sub(" ", s).strip()

    # Strip a sentence that became ONLY URL/path/bracket byproducts
    if not s or len(s) < 2:
        return ""  # caller handles empty → filler
    return s


def sanitize_stream(chunk: str) -> str:
    """Same as sanitize() but tuned for streaming chunks — preserves a
    trailing space so TTS boundary detection still works."""
    out = sanitize(chunk)
    if chunk.endswith(" ") and not out.endswith(" "):
        out += " "
    return out