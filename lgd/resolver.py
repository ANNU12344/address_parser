"""
lookup(): district / sub-district / village / state of one address.
apply_to_parsed(): write that result into the LLM's parsed address.

Steps of lookup()
  1. find the LGD names written in the address           (LgdData.find_names)
  2. district     : every name + the pin code is evidence -> voting
  3. sub-district : only names, only inside the chosen district -> voting
  4. village      : an LGD village name written in the address, inside the chosen
                    district (and sub-district), not only inside a road / GPU / landmark name;
                    a village of the address's pin code is preferred and gets high confidence
  5. GP / block   : the gram panchayat and block LGD links to THAT village (never guessed
                    from the pin code alone: one pin code covers many GPs)
  6. zila panchayat: the Zila Panchayat of the chosen district
  7. state        : Sikkim if a district was found, or pin 737..., or "Sikkim" is written
  +  pincode_area : every village / GP / block / sub-district of the pin code, only as a
                    list for a person to check (nothing is filled from it)
"""
import re
from collections import defaultdict

from .db import get_data
from .settings import (LEVEL_RANK, NO_RANK, STATE_CODE, STATE_NAME, STATE_PIN_PREFIX,
                       SUB_DISTRICT_LEVELS)
from .text import norm
from .voting import decide

PINCODE = re.compile(r"\b(7\d{5})\b")      # 6 digits starting with 7 (Sikkim: 737xxx)

# A village name right after one of these words is certainly meant as the village
VILLAGE_WORD = r"\b(vill|village|gaon)\.?\s+"
# A name that is also one of these is the town / headquarters, never "the village"
# (Gangtok, Rangpo, Singtam, Soreng). A name that is also a sub-district (Dentam,
# Yuksom, Chungthang ...) can be the village: see _decide_village.
ALWAYS_BIGGER = {"district", "town"}
PIN_AREA_MAX_LIST = 20                       # longer village/GP lists are given as a count only


def lookup(address, pincode=None, skip_phrases=()):
    """LGD district / sub-district / village / state for an address text.

    pincode      : the pin code the LLM found; if not given it is taken from the text.
    skip_phrases : phrases of the address whose words must not count as the village
                   (road, GPU, landmark ...: "Kewzing" in "Kewzing-Ravangla Road").

    Returns
      {"state", "district", "sub_district", "village", "gram_panchayat", "block",
       "zila_panchayat": {...} | None each,
       "pincode_area": {...} | None, "district_candidates": [...], "notes": [...]}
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

    result = {"state": None, "district": None, "sub_district": None, "village": None,
              "gram_panchayat": None, "block": None, "zila_panchayat": None,
              "pincode_area": _pincode_area(data, pincode),
              "district_candidates": [], "notes": notes}

    district, confidence = _decide_district(data, names, pincode, result, notes)
    if district is not None and confidence != "low":
        _decide_sub_district(data, names, district, result, notes)
        _decide_village(data, address, skip_phrases, district, pincode, result, notes)
        _village_gp_and_block(data, result, notes)
        _zila_panchayat(data, district, confidence, result)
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
# Village
# ---------------------------------------------------------------------------
def _decide_village(data, address, skip_phrases, district, pincode, result, notes):
    """Fill result["village"] with the LGD village written in the address.

    Only villages of the chosen district (and of the chosen sub-district, if any).
    Not counted: a name written only inside a skipped phrase ("Chumlok" in
    "Ralong-Chumlok GPU"), and a name that is also a district / sub-district / town
    ("Gangtok" is a village in LGD too, but in an address it means the town).

    The pin code CHECKS the village, it never picks one by itself:
      * two villages written, only one has the address's pin code -> that one
      * the village has the pin code              -> high confidence
      * the pin code's villages are known in LGD but this one is not among them
                                                  -> medium (LGD pin data is incomplete)
    Still two or more villages -> none is chosen, the candidates are noted.
    """
    # the address without the skipped phrases ("xskipx" keeps the words around apart)
    text = f" {norm(address)} "
    for phrase in skip_phrases:
        if phrase:
            text = text.replace(f" {norm(phrase)} ", " xskipx ", 1)

    sub_district = result["sub_district"]["code"] if result["sub_district"] else None
    # the villages that LGD gives this pin code (empty if the pin code is unknown)
    pin_villages = data.pin_villages.get(pincode, set()) if pincode else set()
    addr_n = norm(address)

    found = {}                                     # village code -> (name, spelling, sd)
    shared = set()                                 # spellings that are also a sub-district name
    for spelling, entries in data.find_names(text).items():
        levels = {level for level, _, ds, _ in entries if district in ds}
        if levels & ALWAYS_BIGGER:                 # Gangtok, Rangpo, Singtam, Soreng: the town
            continue
        is_sub_district = "sub_district" in levels
        keyword = re.search(VILLAGE_WORD + re.escape(spelling) + r"\b", addr_n) is not None
        for code, name, sd in data.villages.get(spelling, []):
            if data.sub_district.get(sd, (None, None))[1] != district:
                continue
            # Dentam, Yuksom, Chungthang ... are a sub-division AND a village: taken as the
            # village only when written as one ("Vill Dentam") or the pin code has this village
            if is_sub_district and not (keyword or code in pin_villages):
                continue
            found[code] = (name, spelling, sd)
            if is_sub_district:
                shared.add(spelling)

    # a village inside the chosen sub-district is preferred over one elsewhere in the district
    if sub_district is not None and any(sd == sub_district for _, _, sd in found.values()):
        found = {c: v for c, v in found.items() if v[2] == sub_district}

    if len(found) > 1 and pin_villages:
        with_pin = {c: v for c, v in found.items() if c in pin_villages}
        if len(with_pin) == 1:
            found = with_pin                      # the pin code settles which one

    if not found:
        return
    if len(found) > 1:
        notes.append("village ambiguous: " + " / ".join(sorted(n for n, _, _ in found.values())))
        return

    code, (name, spelling, sd) = next(iter(found.items()))
    with_keyword = re.search(VILLAGE_WORD + re.escape(spelling) + r"\b", norm(address)) is not None
    has_pin = code in pin_villages
    pin_disagrees = bool(pin_villages) and not has_pin

    evidence, conflicting = [f"name:{spelling}"], []
    if with_keyword:
        evidence.append("written as village")
    if sd == sub_district:
        evidence.append(f"sub_district:{data.sub_district[sd][0]}")
    if has_pin:
        evidence.append(f"pincode:{pincode}")
    elif pin_disagrees:
        conflicting.append(f"pincode:{pincode}")

    if spelling in shared and not with_keyword:
        # "Dentam" may mean the sub-division only: the pin code is not enough for high
        confidence = "medium"
        conflicting.append(f"also sub_district:{spelling}")
    elif with_keyword or has_pin or (sd == sub_district and not pin_disagrees):
        confidence = "high"
    else:
        confidence = "medium"
    result["village"] = {"name": name, "code": code, "confidence": confidence,
                         "sub_district": data.sub_district[sd][0],
                         "evidence": evidence, "conflicting": conflicting}


# ---------------------------------------------------------------------------
# Gram panchayat and block of the village, Zila Panchayat of the district
# ---------------------------------------------------------------------------
def _village_gp_and_block(data, result, notes):
    """The GP and block that LGD links to the chosen village (same confidence as the village)."""
    village = result["village"]
    if not village:
        return
    for key, links in (("gram_panchayat", data.village_gps.get(village["code"], [])),
                       ("block", data.village_blocks.get(village["code"], []))):
        unique = sorted(set(links))
        if len(unique) == 1:
            code, name = unique[0]
            result[key] = {"name": name, "code": code, "confidence": village["confidence"],
                           "evidence": [f"village:{village['name']}"], "conflicting": []}
        elif len(unique) > 1:
            notes.append(f"{key} of village {village['name']} is not unique in LGD: "
                         + " / ".join(n for _, n in unique))


def _zila_panchayat(data, district, confidence, result):
    """The Zila Panchayat of the district ("Pakyong District" -> "Pakyong")."""
    zp = data.zila_panchayat.get(district)
    if zp:
        result["zila_panchayat"] = {"name": data.district_name[district], "code": zp[0],
                                    "lgd_name": zp[1], "confidence": confidence,
                                    "evidence": [f"district:{data.district_name[district]}"],
                                    "conflicting": []}


# ---------------------------------------------------------------------------
# Pin code area (for a person to check; nothing is filled from it)
# ---------------------------------------------------------------------------
def _pincode_area(data, pincode):
    """Every village / GP / block / sub-district that LGD gives this pin code."""
    codes = data.pin_villages.get(pincode, set()) if pincode else set()
    if not codes:
        return None
    sds = {data.village_info[c][1] for c in codes if c in data.village_info}
    villages = sorted({data.village_info[c][0] for c in codes if c in data.village_info})
    gps = sorted({n for c in codes for _, n in data.village_gps.get(c, [])})
    area = {
        "pincode": pincode,
        "village_count": len(villages),
        "gram_panchayat_count": len(gps),
        "blocks": sorted({n for c in codes for _, n in data.village_blocks.get(c, [])}),
        "sub_districts": sorted(data.sub_district[sd][0] for sd in sds if sd in data.sub_district),
    }
    # A big pin code (737126 has ~140 villages) would flood the output:
    # the full lists are given only when they are short.
    if len(villages) <= PIN_AREA_MAX_LIST:
        area["villages"] = villages
    if len(gps) <= PIN_AREA_MAX_LIST:
        area["gram_panchayats"] = gps
    return area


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
def _core(name):
    """A GP / block / ZP name without its kind word, to compare written and LGD names:
    "Namthang Maneydara GPU" -> "namthang maneydara", "Namchi BAC" -> "namchi"."""
    words = re.sub(r"\b(gpu|gp|gram panchayat|bac|block|zilla|zila|panchayat|district)\b", " ",
                   norm(name))
    return " ".join(words.split())


def apply_to_parsed(parsed, lgd, flags):
    """Write the LGD district / sub-district / village / state into `parsed` (the LLM output),
    and the village's GP / block and the district's zila panchayat into EMPTY fields.

    Only high or medium confidence is written. Every change, and every reason
    for NOT changing, is added to `flags`, so what was written in the address
    stays visible.
    """
    if not lgd or "error" in lgd:
        flags.append(f"LGD lookup skipped: {lgd.get('error') if lgd else 'no data'}")
        return

    for key in ("district", "sub_district", "village"):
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

    # GP / block / zila panchayat: only into an EMPTY field. What the address itself
    # says ("Namthang Maneydara GPU") stays; a different LGD answer is only reported.
    for key, suffix in (("gram_panchayat", " GPU"), ("block", ""), ("zila_panchayat", "")):
        found = lgd.get(key)
        if not found or found["confidence"] not in ("high", "medium"):
            continue
        value = found["name"] + suffix
        written = parsed.get(key)
        if not written:
            parsed[key] = value
            flags.append(f"{key} from LGD ({found['confidence']}): {value!r}"
                         f"  [{', '.join(found['evidence'])}]")
        elif _core(written) != _core(found["name"]):
            flags.append(f"{key}: address says {written!r}, LGD says {value!r} (address kept)")

    if lgd.get("state") and parsed.get("state") != lgd["state"]["name"]:
        parsed["state"] = lgd["state"]["name"]

    for note in lgd.get("notes", []):
        flags.append(f"LGD: {note}")
