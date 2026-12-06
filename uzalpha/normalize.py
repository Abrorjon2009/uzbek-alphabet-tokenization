"""Text normalization and alphabet conversion for Uzbek Latin.

Three text conditions are compared in this project:

* ``old``      - current (1995) Latin alphabet: Oʻ, Gʻ, Sh, Ch, with the
                 official ʻ (U+02BB).
* ``old_apostrophe`` - the same, but typed with a plain ' (U+0027), the way
                 most people actually write it.
* ``og_only``  - only Oʻ/Gʻ replaced with Ö/Ğ; Sh/Ch kept as two letters.
* ``new``      - 2026 reform: Oʻ->Ö, Gʻ->Ğ, Sh->Ş, Ch->Ç.

Before conversion, every apostrophe-like mark written after O/G is mapped to
the official character U+02BB MODIFIER LETTER TURNED COMMA, because real
corpora mix ʻ, ', ‘, ’, ` and ʼ.
"""

from __future__ import annotations

import re

TURNED_COMMA = "ʻ"  # ʻ  the official mark in Oʻ and Gʻ

# Characters people actually type in place of ʻ
APOSTROPHE_VARIANTS = {
    "turned_comma": "ʻ",  # ʻ  correct
    "apostrophe": "'",         # '  ASCII apostrophe (most common on keyboards)
    "left_quote": "‘",    # ‘  left single quotation mark (Word/phones autocorrect)
    "backtick": "`",           # `  grave accent
}

_MARKS = "ʻ'‘’`ʼ"
_OG_MARK = re.compile(rf"([OoGg])[{re.escape(_MARKS)}]")

# Order matters: handle two-letter upper case before mixed case.
_NEW_OG = [
    ("O" + TURNED_COMMA, "Ö"),
    ("o" + TURNED_COMMA, "ö"),
    ("G" + TURNED_COMMA, "Ğ"),
    ("g" + TURNED_COMMA, "ğ"),
]
_NEW_SHCH = [
    ("SH", "Ş"), ("Sh", "Ş"), ("sh", "ş"),
    ("CH", "Ç"), ("Ch", "Ç"), ("ch", "ç"),
]


def normalize_og(text: str) -> str:
    """Map any apostrophe-like mark after O/G to the official ʻ (U+02BB)."""
    return _OG_MARK.sub(lambda m: m.group(1) + TURNED_COMMA, text)


def with_variant(text: str, variant: str) -> str:
    """Rewrite normalized text so that Oʻ/Gʻ use a chosen apostrophe variant."""
    mark = APOSTROPHE_VARIANTS[variant]
    return normalize_og(text).replace(TURNED_COMMA, mark)


def to_condition(text: str, condition: str) -> str:
    """Return ``text`` (any apostrophe style) in the requested condition."""
    text = normalize_og(text)
    if condition == "old":
        return text
    if condition == "old_apostrophe":
        return text.replace(TURNED_COMMA, "'")
    for a, b in _NEW_OG:
        text = text.replace(a, b)
    if condition == "og_only":
        return text
    if condition == "new":
        for a, b in _NEW_SHCH:
            text = text.replace(a, b)
        return text
    raise ValueError(f"unknown condition: {condition!r}")


CONDITIONS = ("old", "old_apostrophe", "og_only", "new")
