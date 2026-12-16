"""
address_cleanup.py - last step of parse(): write short forms out in full and
give the address category tags.

    1. expand(parsed, flags)
         "1st flr"              -> "1st Floor"
         "Rorathang-Rongli Rd"  -> "Rorathang-Rongli Road"
         "Nr. Rorathang Bridge" -> "Near Rorathang Bridge"
       Every change is written to flags, so the original text is never lost.

    2. tags(address, parsed) -> list of category tags, e.g.
         ["abbreviated_floor", "abbreviated_road", "abbreviated_landmark",
          "legacy_district_name", "missing_commas"]

It runs AFTER the LGD lookup, because the LGD village skip-list uses the
values exactly as they are written in the address.
"""

import re

# tag suffix, pattern (one short form, whole word), full form
ABBREVIATIONS = [
    ("house_number", r"\bh\.?\s?no\b\.?",      "House No."),
    ("floor",        r"\bflr\b\.?",            "Floor"),
    ("road",         r"\brd\b\.?",             "Road"),
    ("landmark",     r"\bnr\b\.?",             "Near"),
    ("landmark",     r"\bopp\b\.?",            "Opposite"),
    ("quarter",      r"\bqtrs?\b\.?",          "Quarter"),
    ("building",     r"\bapts?\b\.?",          "Apartments"),
    ("building",     r"\bbldg\b\.?",           "Building"),
    ("village",      r"\bvill\b\.?",           "Village"),
]
ABBREVIATIONS = [(tag, re.compile(p, re.I), full) for tag, p, full in ABBREVIATIONS]

# "East Sikkim", "South District" ... : district names used before 2021
LEGACY_DISTRICT = re.compile(r"\b(east|west|north|south)\s+(sikkim|district)\b", re.I)
SEPARATOR = re.compile(r"[,;\n]")
MIN_WORDS_FOR_COMMAS = 6


def _expand_text(text):
    """Return (new text, set of tag suffixes that were expanded)."""
    used = set()
    for tag, pattern, full in ABBREVIATIONS:
        new = pattern.sub(full, text)
        if new != text:
            used.add(tag)
            text = new
    return re.sub(r"\s{2,}", " ", text).strip(), used


def expand(parsed, flags):
    """Write short forms in full in every parsed value (lists too)."""
    for key, value in parsed.items():
        if isinstance(value, str):
            new, used = _expand_text(value)
            if used:
                parsed[key] = new
                flags.append(f"{key}: short form written in full: {value!r} -> {new!r}")
        elif isinstance(value, list):
            new_list = [_expand_text(v)[0] if isinstance(v, str) else v for v in value]
            if new_list != value:
                parsed[key] = new_list
                flags.append(f"{key}: short form written in full: {value!r} -> {new_list!r}")


def tags(address):
    """Category tags of the address as it was written."""
    found = []
    for tag, pattern, _ in ABBREVIATIONS:
        name = f"abbreviated_{tag}"
        if name not in found and pattern.search(address):
            found.append(name)
    if LEGACY_DISTRICT.search(address):
        found.append("legacy_district_name")
    if not SEPARATOR.search(address) and len(address.split()) >= MIN_WORDS_FOR_COMMAS:
        found.append("missing_commas")
    return found
