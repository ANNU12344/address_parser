

"""
Sikkim address parser with Ollama (local LLM) + strict validation.

Guarantee: every value in the output is text that is written in the input address.
Anything the LLM invents is removed, and anything put under the wrong key is moved
to the key its keyword belongs to (road -> road, flat -> flat, village -> village ...).

Usage (PowerShell, inside your venv, Ollama running):
    python -m pip install requests
    python parse_with_ollama.py                                  # parses sikkim_addresses.txt
    python parse_with_ollama.py --file my_addresses.txt
    python parse_with_ollama.py --address "H. No. 4 Namchi bazaar ... 737126"
    python parse_with_ollama.py --model gemma3:4b

Output: ONE file, parsed_addresses.json, a list like
    [
      {
        "input_address": "...",
        "parsed_address": { "state": ..., "district": ..., ... },
        "flags": [ ...what the validation corrected... ]
      },
      ...
    ]
The 10 main keys are always present (null if not written in the address),
followed by the additional keys.
"""
import argparse
import json
import re
import sys

import requests

import lgd_lookup               # district / sub-district / state from the LGD tables

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma3:1b"     # more accurate: --model gemma4:e4b  (or gemma3:4b)
OUTPUT_FILE = "parsed_addresses.json"

# ---------------------------------------------------------------------------
# Keys. Each key has the keyword that must be written in the address for it.
# ---------------------------------------------------------------------------
KEYWORD_FIELDS = {
    # unit / premises
    "house_number":  r"\b(h\s?\.?\s?no|house\s?(no|number)?)\b",
    "flat":          r"\b(flat|apt\s?no)\b",
    "quarter":       r"\b(quarter|qtr|qr)\b",
    "shop":          r"\bshop\b",
    "room":          r"\broom\b",
    "plot":          r"\bplot\b",
    "floor":         r"\bfloor\b",
    "building_name": r"\b(building|bldg|apartments?|apts?|residency|complex|tower|hotel|homestay|lodge|villa|annexe)\b",
    # street level
    "road":          r"\b(road|rd|marg|nh|highway|lane|street|st)\b",
    "landmark":      r"^(near|nr|opp|opposite|behind|beside|above|below|next to)\b",
    "bazar":         r"\b(bazar|bazaar|market)\b",
    # LGD levels
    "village":       r"\b(village|vill|gaon)\b",
    "ward":          r"\bward\b",
    "zila_panchayat": r"\b(zil+a\s*panchayat|zp|zil+a\s*parishad)\b",
    "gram_panchayat": r"\b(gp|gpu|gram\s*panchayat|gram panchayat unit)\b",
    "block":         r"\b(bac|block)\b",
    "sub_district":  r"\b(sub[- ]?division|sdm|tehsil|sub[- ]?district)\b",
    "municipality":  r"\b(municipal|nagar panchayat|np|mc|corporation)\b",
    "post_office":   r"\b(po|p\s?\.?\s?o|post office)\b",
    "district":      r"\b(east|west|north|south)\s+sikkim\b|\b(district|dist)\b",
}
KW = {k: re.compile(v, re.I) for k, v in KEYWORD_FIELDS.items()}

# keys that hold a number/unit (never moved to locality); the rest are place names
UNIT_FIELDS = {"house_number", "flat", "quarter", "shop", "room", "plot", "floor"}

FIELDS = ["care_of"] + list(KEYWORD_FIELDS) + ["locality", "state", "pincode"]

# Order of keys in parsed_address: the 10 main keys first, then the additional keys
MAIN_KEYS = ["state", "district", "sub_district", "village", "pincode", "house_number",
             "ward", "zila_panchayat", "gram_panchayat", "block"]
EXTRA_KEYS = ["care_of", "flat", "quarter", "shop", "room", "plot", "floor", "building_name",
              "road", "landmark", "bazar", "municipality", "post_office", "locality"]
assert set(MAIN_KEYS + EXTRA_KEYS) == set(FIELDS), "key lists out of sync"

SCHEMA = {
    "type": "object",
    "properties": {f: ({"type": "array", "items": {"type": "string"}} if f == "locality"
                       else {"type": ["string", "null"]}) for f in FIELDS},
    "required": FIELDS,
}

SYSTEM_PROMPT = """You extract parts of a postal address from Sikkim, India.
Return ONLY one JSON object with EXACTLY the keys in the OUTPUT SCHEMA. No text before or after it.

=== RULE 1: COPY, NEVER CREATE ===
- Every value must be copied from the address exactly as written (same spelling, case, dots, hyphens).
- NEVER guess, infer, correct, translate, expand or complete a value.
  Example: "Vill" stays "Vill" (not "Village"); "Gangtok" alone does NOT mean "East Sikkim".
- Do not use your own knowledge of Sikkim. If a part is not written, its value is null.
- Only exception: pincode is returned as the 6 digits with spaces removed ("737 101" -> "737101").

=== RULE 2: A KEYWORD DECIDES THE KEY ===
A phrase goes to a key ONLY if it contains that key's keyword as a separate word.
Short keywords (GP, GPU, ZP, BAC, NP, MC, PO, Rd, NH, Nr, Opp, Qtr) count only as whole words,
never as part of a longer word (e.g. "Mcleod" is NOT MC, "Pong" is NOT PO).

Key            | Keyword(s)                                               | Copy
care_of        | C/o, S/o, D/o, W/o                                       | the NAME only, without the keyword
house_number   | H.No, H No, House No                                     | keyword + number   "H.No. 21"
flat           | Flat                                                     | keyword + number   "Flat 3B"
quarter        | Quarter, Qtr                                             | keyword + number   "Qtr No. B-12"
shop           | Shop                                                     | keyword + number   "Shop No. 7"
room           | Room                                                     | keyword + number   "Room 204"
plot           | Plot                                                     | keyword + number   "Plot 15"
floor          | Floor                                                    | whole phrase       "2nd Floor"
building_name  | Building, Bldg, Apartment, Apts, Residency, Complex, Hotel, Homestay | whole name
road           | Road, Rd, Marg, NH, Highway, Lane, Street                | whole name         "MG Marg"
landmark       | Near, Nr, Opp, Opposite, Behind, Beside, Above, Below (at the START of the phrase) | whole phrase
bazar          | Bazar, Bazaar, Market                                    | whole name         "Namchi Bazar"
village        | Village, Vill, Gaon                                      | whole phrase       "Vill Kitam"
ward           | Ward                                                     | whole phrase       "Ward No. 3"
zila_panchayat | Zilla Panchayat, Zila Panchayat, ZP                      | whole name
gram_panchayat | GP, GPU, Gram Panchayat                                  | whole name         "Namthang Maneydara GPU"
block          | BAC, Block                                               | whole name         "Namchi BAC"
sub_district   | Sub-division, Subdivision, SDM, Tehsil, Sub-district     | whole name
municipality   | Municipal, Municipality, Nagar Panchayat, NP, MC         | whole name
post_office    | PO, P.O., Post Office                                    | keyword + name     "PO Namchi"
district       | "East/West/North/South Sikkim", or a name + "District"   | whole phrase
state          | the word "Sikkim" standing ALONE (not inside a district phrase) | "Sikkim"
pincode        | a 6-digit number starting with 7                         | digits only
locality       | a place name with NO keyword at all                      | list, written order, no repeats
unassigned     | anything left that fits no rule (phone numbers, bare numbers, person names without C/o, unknown words) | list

=== RULE 3: HOW TO CUT THE ADDRESS INTO PHRASES ===
1. Split the address at commas, semicolons, new lines and " - ".
2. If a piece still contains two keywords of different keys, split it again just before the second keyword.
   "H.No 21 Flat 3B" -> "H.No 21" | "Flat 3B";  "Vill Kitam PO Namchi" -> "Vill Kitam" | "PO Namchi"
3. Keywords at the START (H.No, Flat, Vill, PO, Ward, Near, Opp...) take the words AFTER them up to the next cut.
   Keywords at the END (Road, Marg, Bazar, GPU, BAC, District...) take the words BEFORE them back to the previous cut.

=== RULE 4: CONFLICTS ===
- If a phrase has two keywords, the LAST keyword (the head word) decides.
  "Namchi Bazar Road" -> road (not bazar).  "Hotel Mayur Lane" -> road.  "Market Complex" -> building_name.
- Exception: a landmark word at the START wins over everything. "Near Namchi Bazar" -> landmark.
- A place name WITHOUT a keyword always goes to locality, even if you know it is a district, block or town.
  "Gangtok", "Namchi", "Rangpo" alone -> locality.
- "East Sikkim" is district. Do NOT also put "Sikkim" in state unless "Sikkim" is written a second time on its own.
- The same text must never appear in two keys.
- If one key matches two different phrases, keep the FIRST in that key and put the second in unassigned.
- When unsure which key fits, use unassigned. A wrong key is worse than unassigned.

=== OUTPUT SCHEMA (all keys always present) ===
{"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,
"floor":null,"building_name":null,"road":null,"landmark":null,"bazar":null,"village":null,"ward":null,
"zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":null,
"post_office":null,"district":null,"state":null,"pincode":null,"locality":[],"unassigned":[]}

=== EXAMPLES ===
Address: C/o Pema Lepcha, H.No. 21 Flat 3B, Ground Floor, Denzong Residency, Near SBI ATM, MG Marg, Gangtok, PO Gangtok, East Sikkim 737101
Output: {"care_of":"Pema Lepcha","house_number":"H.No. 21","flat":"Flat 3B","quarter":null,"shop":null,"room":null,"plot":null,"floor":"Ground Floor","building_name":"Denzong Residency","road":"MG Marg","landmark":"Near SBI ATM","bazar":null,"village":null,"ward":null,"zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":null,"post_office":"PO Gangtok","district":"East Sikkim","state":null,"pincode":"737101","locality":["Gangtok"],"unassigned":[]}

Address: Vill Kitam, Namthang Maneydara GPU, Namchi BAC, South District, Sikkim - 737 126, Mob 9876543210
Output: {"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,"floor":null,"building_name":null,"road":null,"landmark":null,"bazar":null,"village":"Vill Kitam","ward":null,"zila_panchayat":null,"gram_panchayat":"Namthang Maneydara GPU","block":"Namchi BAC","sub_district":null,"municipality":null,"post_office":null,"district":"South District","state":"Sikkim","pincode":"737126","locality":[],"unassigned":["Mob 9876543210"]}

Address: Namchi Bazar Road, Opp. Central Park, Ward 5, Namchi Municipal Council, Rangpo, 45
Output: {"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,"floor":null,"building_name":null,"road":"Namchi Bazar Road","landmark":"Opp. Central Park","bazar":null,"village":null,"ward":"Ward 5","zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":"Namchi Municipal Council","post_office":null,"district":null,"state":null,"pincode":null,"locality":["Rangpo"],"unassigned":["45"]}

=== BEFORE ANSWERING, CHECK ===
1. Every value can be found word-for-word in the address.
2. No text is used in two keys.
3. Every non-null key (except locality/unassigned) contains its keyword.
4. Every phrase of the address is used somewhere (a key, locality or unassigned).
"""

FEW_SHOT = [
    ("Quarter No. B-12, Chandmari, Near Chandmari Bus Stop, Gangtok, East Sikkim 737101",
     {"quarter": "Quarter No. B-12", "landmark": "Near Chandmari Bus Stop",
      "locality": ["Chandmari", "Gangtok"], "district": "East Sikkim", "state": "Sikkim",
      "pincode": "737101"}),
    ("Village Kitam, PO Namchi, Namchi District, Sikkim 737126",
     {"village": "Village Kitam", "post_office": "PO Namchi", "district": "Namchi District",
      "state": "Sikkim", "pincode": "737126"}),
    ("H No 7 Jorethang Bazar Jorethang Ward 2 Sumbuk BAC Jorethang Namchi 737121",
     {"house_number": "H No 7", "bazar": "Jorethang Bazar", "ward": "Ward 2", "block": "Sumbuk BAC",
      "locality": ["Jorethang", "Namchi"], "pincode": "737121"}),
    ("H.No. 12, Ward No. 5, Namthang Maneydara GPU, Namthang BAC, Namchi Zilla Panchayat, Namchi District, Sikkim",
     {"house_number": "H.No. 12", "ward": "Ward No. 5", "gram_panchayat": "Namthang Maneydara GPU",
      "block": "Namthang BAC", "zila_panchayat": "Namchi Zilla Panchayat",
      "district": "Namchi District", "state": "Sikkim"}),
    ("flat 2a sonam apts nr white hall mg marg gtk sikkim",
     {"flat": "flat 2a", "building_name": "sonam apts", "landmark": "nr white hall",
      "road": "mg marg", "locality": ["gtk"], "state": "sikkim"}),
    ("Shop 12, 2nd Floor, Lhamo Building, NH 10, Tadong, Gangtok, Sikkim 737102",
     {"shop": "Shop 12", "floor": "2nd Floor", "building_name": "Lhamo Building", "road": "NH 10",
      "locality": ["Tadong", "Gangtok"], "state": "Sikkim", "pincode": "737102"}),
]


def full(d):
    return {f: d.get(f, [] if f == "locality" else None) for f in FIELDS}


def build_messages(address):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for a, out in FEW_SHOT:
        msgs.append({"role": "user", "content": f"Address: {a}"})
        msgs.append({"role": "assistant", "content": json.dumps(full(out), ensure_ascii=False)})
    msgs.append({"role": "user", "content": f"Address: {address}"})
    return msgs


def call_llm(address, model):
    payload = {
        "model": model,
        "messages": build_messages(address),
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": 8192, "seed": 42},
        "keep_alive": "10m",
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=300)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[\s,.\-()/:]+", " ", s.lower()).strip()


def matching_key(value):
    """The key whose keyword is in this value (landmark first, then units, then places)."""
    for k in KEYWORD_FIELDS:
        if KW[k].search(value):
            return k
    return None


SEPARATORS = re.compile(r"[,;\n]|\s+-\s+")      # how the address is cut into pieces
PINCODE_RE = re.compile(r"\b7\d{5}\b")


def landmark_piece(address):
    """The WHOLE piece of the address (between commas) that starts with a landmark
    word, copied as written:  "..., Near M.G. Marg Arithang, Gangtok" -> "Near M.G. Marg Arithang".

    None when there is no such piece, or when the address has no commas at all /
    the piece holds the pin code (then the piece is too long to be only a landmark).
    """
    pieces = [p.strip() for p in SEPARATORS.split(address)]
    if len([p for p in pieces if p]) < 2:
        return None
    for piece in pieces:
        if piece and KW["landmark"].search(piece) and not PINCODE_RE.search(piece):
            return piece
    return None


def validate(address, raw):
    addr_n = " " + norm(address) + " "
    out = {f: ([] if f == "locality" else None) for f in FIELDS}
    flags = []

    def in_address(v):
        return isinstance(v, str) and v.strip() and f" {norm(v)} " in addr_n

    # 1. keep only text that is written in the address
    items = []                                   # (key the LLM chose, value)
    for f in FIELDS:
        v = raw.get(f)
        if f in ("state", "pincode"):
            continue                             # taken from the address itself below
        for val in (v if isinstance(v, list) else [v]):
            if not val or not isinstance(val, str) or not val.strip():
                continue
            if not in_address(val):
                flags.append(f"removed {f} (not in address): {val!r}")
                continue
            items.append((f, val.strip()))

    # 2. put every value under the key its keyword belongs to
    for f, val in items:
        if f == "care_of":
            out["care_of"] = out["care_of"] or val
            continue
        if KW["landmark"].search(val):
            target = "landmark"                  # "Near District Hospital" is a landmark
        elif f in KW and KW[f].search(val):
            target = f                           # LLM was right
        else:
            target = matching_key(val)           # keyword says where it belongs
            if target is None:
                if f in UNIT_FIELDS:
                    flags.append(f"removed {f} (no keyword): {val!r}")
                    continue
                target = "locality"
            if target != f:
                flags.append(f"moved {val!r}: {f} -> {target}")
        if target == "locality":
            out["locality"].append(val)
        elif out[target] is None:
            out[target] = val
        elif norm(out[target]) != norm(val):
            flags.append(f"second value for {target} kept in locality: {val!r}")
            if target not in UNIT_FIELDS:
                out["locality"].append(val)

    # 2b. landmark = the whole piece "Near ... " up to the next comma, never only a part.
    #     The LLM sometimes cuts "Near M.G. Marg Arithang" into "Near M.G. Marg" + "Arithang".
    piece = landmark_piece(address)
    if piece:
        if out["landmark"] != piece:
            flags.append(f"landmark set to the whole phrase: {out['landmark']!r} -> {piece!r}")
            out["landmark"] = piece
        # a value that is written ONLY inside the landmark phrase belongs to the landmark
        rest = addr_n.replace(f" {norm(piece)} ", " | ", 1)
        for f in FIELDS:
            if f in ("landmark", "locality", "state", "pincode", "care_of") or not out[f]:
                continue
            v = f" {norm(out[f])} "
            if v in f" {norm(piece)} " and v not in rest:
                flags.append(f"removed {f} (part of the landmark): {out[f]!r}")
                out[f] = None

    # 3. pincode, state, district straight from the address text
    m = re.search(r"\b(7\d{5})\b", address)
    out["pincode"] = m.group(1) if m else None
    out["state"] = "Sikkim" if re.search(r"sikkim", address, re.I) else None
    if not out["district"]:
        dm = re.search(r"\b(east|west|north|south)\s+sikkim\b", address, re.I)
        if not dm:
            for cand in re.finditer(r"\b([a-z]+)\s+(district|dist)\b", address, re.I):
                inside_landmark = out["landmark"] and norm(cand.group(0)) in norm(out["landmark"])
                if cand.group(1).lower() not in ("near", "nr", "opp", "behind", "beside") \
                        and not inside_landmark:
                    dm = cand
                    break
        if dm:
            out["district"] = dm.group(0)

    # 4. locality: drop names that are only inside another key's phrase, and repeats
    used = sorted((norm(out[f]) for f in FIELDS if f not in ("locality", "state", "pincode")
                   and out[f]), key=len, reverse=True)
    remainder = addr_n
    for u in used:
        remainder = remainder.replace(" " + u + " ", " | ", 1)
    cleaned = []
    for p in out["locality"]:
        pn = norm(p)
        if pn == "sikkim" or f" {pn} " not in remainder:
            continue
        if pn not in [norm(c) for c in cleaned]:
            cleaned.append(p)
    cleaned.sort(key=lambda p: addr_n.find(f" {norm(p)} "))   # keep the written order
    out["locality"] = cleaned

    return out, flags


# def parse(address, model):
#     raw = call_llm(address, model)
#     clean, flags = validate(address, raw)
#     parsed = {k: clean[k] for k in MAIN_KEYS + EXTRA_KEYS}     # fixed key order
#     return {"input_address": address, "parsed_address": parsed, "flags": flags}


def parse(address, model, use_lgd=True):
    """LLM extracts what is written; then the LGD tables (lgd_lookup.py) give the
    correct district / sub-district / state. The LLM never decides the district."""
    raw = call_llm(address, model)
    clean, flags = validate(address, raw)
    parsed = {k: clean[k] for k in MAIN_KEYS + EXTRA_KEYS}     # fixed key order
    lgd = None
    if use_lgd:
        lgd = lgd_lookup.lookup(address, parsed.get("pincode"))
        lgd_lookup.apply_to_parsed(parsed, lgd, flags)
    return {"input_address": address, "parsed_address": parsed, "flags": flags, "lgd": lgd}


def empty_parsed():
    return {k: ([] if k == "locality" else None) for k in MAIN_KEYS + EXTRA_KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="sikkim_addresses.txt")
    ap.add_argument("--address")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--output", default=OUTPUT_FILE)
    ap.add_argument("--no-lgd", action="store_true",
                    help="do not look up district / sub-district in the LGD tables")
    args = ap.parse_args()
    use_lgd = not args.no_lgd

    if args.address:
        print(json.dumps(parse(args.address, args.model, use_lgd), indent=2, ensure_ascii=False))
        return

    with open(args.file, encoding="utf-8") as f:
        addresses = [l.strip() for l in f if l.strip()]

    results = []
    for i, a in enumerate(addresses, 1):
        try:
            res = parse(a, args.model, use_lgd)
        except Exception as e:                   # keep going; record the error
            res = {"input_address": a, "parsed_address": empty_parsed(),
                   "flags": [f"error: {e}"], "lgd": None}
        results.append(res)
        p = res["parsed_address"]
        print(f"[{i}/{len(addresses)}] {a}\n        district: {p.get('district')}"
              f"  sub_district: {p.get('sub_district')}  state: {p.get('state')}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} addresses to {args.output}")


if __name__ == "__main__":
    sys.exit(main())