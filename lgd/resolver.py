"""
lookup(): district / sub-district / state of one address.
apply_to_parsed(): write that result into the LLM's parsed address.

Steps of lookup()
  1. find the LGD names written in the address           (LgdData.find_names)
  2. district     : every name + the pin code is evidence -> voting
  3. sub-district : only names, only inside the chosen district -> voting
  4. state        : Sikkim if a district was found, or pin 737..., or "Sikkim" is written
"""
import re
from collections import defaultdict

from .db import get_data
from .settings import (LEVEL_RANK, NO_RANK, STATE_CODE, STATE_NAME, STATE_PIN_PREFIX,
                       SUB_DISTRICT_LEVELS)
from .voting import decide

PINCODE = re.compile(r"\b(7\d{5})\b")      # 6 digits starting with 7 (Sikkim: 737xxx)


def lookup(address, pincode=None):
    """LGD district / sub-district / state for an address text.

    pincode: the pin code the LLM found; if not given it is taken from the text.

    Returns
      {"state": {...} | None, "district": {...} | None, "sub_district": {...} | None,
       "district_candidates": [...], "notes": [...]}
    or {"error": "..."} when the LGD data could not be loaded.
    """
    data, error = get_data()
    if data is None:
        return {"error": f"LGD data not available ({error})"}

    notes = []
    names = data.find_names(address)
    if not pincode:
        match = PINCODE.search(address)
        pincode = match.group(1) if match else None

    result = {"state": None, "district": None, "sub_district": None,
              "district_candidates": [], "notes": notes}

    district, confidence = _decide_district(data, names, pincode, result, notes)
    if district is not None and confidence != "low":
        _decide_sub_district(data, names, district, result, notes)
    if _is_sikkim(address, pincode, district):
        result["state"] = {"name": STATE_NAME, "code": STATE_CODE}
    return result


# ---------------------------------------------------------------------------
# District
# ---------------------------------------------------------------------------
def _decide_district(data, names, pincode, result, notes):
    """Fill result["district"]. Returns (district code or None, confidence)."""
    evidence = []
    best_rank = defaultdict(lambda: NO_RANK)   # district -> most precise kind of name that named it

    # each name written in the address is ONE piece of evidence,
    # pointing to all the districts of all its entries
    for spelling, entries in names.items():
        districts = set()
        for level, name, entry_districts, entry_sds in entries:
            districts |= entry_districts
            for d in entry_districts:
                best_rank[d] = min(best_rank[d], LEVEL_RANK[level])
        evidence.append((f"name:{spelling}", districts))

    # the pin code is one more piece of evidence
    if pincode:
        pin_districts = data.pin_districts.get(pincode)
        if pin_districts:
            evidence.append((f"pincode:{pincode}", set(pin_districts)))
        else:
            notes.append(f"pincode {pincode} is not in LGD village data")

    code, confidence, details = decide(evidence, lambda d: best_rank[d])
    result["district_candidates"] = [data.district_name[d] for d in details["candidates"]]

    if code is None:
        if details["candidates"]:
            notes.append("district ambiguous: " + " / ".join(result["district_candidates"]))
        else:
            notes.append("no LGD name or known pincode in the address")
        return None, None

    result["district"] = {"name": data.district_name[code], "code": code,
                          "confidence": confidence, "evidence": details["agree"],
                          "conflicting": details["disagree"]}
    if details["disagree"]:
        notes.append(f"district {data.district_name[code]}: evidence that disagrees: "
                     + ", ".join(details["disagree"]))
    return code, confidence


# ---------------------------------------------------------------------------
# Sub-district
# ---------------------------------------------------------------------------
def _decide_sub_district(data, names, district, result, notes):
    """Fill result["sub_district"], using names only (never the pin code:
    one pin code covers many sub-districts) and only inside `district`."""
    evidence = []
    best_rank = defaultdict(lambda: NO_RANK)

    for spelling, entries in names.items():
        sub_districts = set()
        for level, name, entry_districts, entry_sds in entries:
            if level not in SUB_DISTRICT_LEVELS:          # block, GP, district, old name: skip
                continue
            inside = {sd for sd in entry_sds
                      if data.sub_district.get(sd, (None, None))[1] == district}
            sub_districts |= inside
            for sd in inside:
                best_rank[sd] = min(best_rank[sd], LEVEL_RANK[level])
        if sub_districts:
            evidence.append((f"name:{spelling}", sub_districts))

    code, confidence, details = decide(evidence, lambda sd: best_rank[sd])

    if code is not None and confidence != "low":
        result["sub_district"] = {"name": data.sub_district[code][0], "code": code,
                                  "confidence": confidence, "evidence": details["agree"],
                                  "conflicting": details["disagree"]}
    elif details["candidates"]:
        notes.append("sub-district ambiguous: "
                     + " / ".join(data.sub_district[sd][0] for sd in details["candidates"]))


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def _is_sikkim(address, pincode, district):
    """Any one of: a Sikkim district was found, the pin code starts with 737,
    or the word "Sikkim" is written."""
    return (district is not None
            or bool(pincode and pincode.startswith(STATE_PIN_PREFIX))
            or re.search(r"sikkim", address, re.I) is not None)


# ---------------------------------------------------------------------------
# Writing into the parsed address
# ---------------------------------------------------------------------------
def apply_to_parsed(parsed, lgd, flags):
    """Write the LGD district / sub-district / state into `parsed` (the LLM output).

    Only high or medium confidence is written. Every change, and every reason
    for NOT changing, is added to `flags`, so what was written in the address
    stays visible.
    """
    if not lgd or "error" in lgd:
        flags.append(f"LGD lookup skipped: {lgd.get('error') if lgd else 'no data'}")
        return

    for key in ("district", "sub_district"):
        found = lgd.get(key)
        written = parsed.get(key)
        if found and found["confidence"] in ("high", "medium"):
            if written != found["name"]:
                parsed[key] = found["name"]
                flags.append(f"{key} from LGD ({found['confidence']}): {written!r} -> {found['name']!r}"
                             f"  [{', '.join(found['evidence'])}]")
        elif found:                                       # low confidence: keep what was written
            flags.append(f"{key} not set: LGD evidence conflicts ({found['name']} vs "
                         f"{', '.join(found['conflicting'])})")

    if lgd.get("state") and parsed.get("state") != lgd["state"]["name"]:
        parsed["state"] = lgd["state"]["name"]

    for note in lgd.get("notes", []):
        flags.append(f"LGD: {note}")
