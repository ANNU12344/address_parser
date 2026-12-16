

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
import os
import re
import sys


import requests

import address_cleanup          # short forms written in full + category tags
from db_config import load_env  # reads .env (OLLAMA_TIMEOUT, OLLAMA_NUM_CTX are optional)
import lgd_lookup               # district / sub-district / state from the LGD tables

OLLAMA_URL = "http://localhost:11434/api/chat"
# From .env (optional). A slow PC (little free RAM -> Windows uses the disk) can need
# minutes per address: raise OLLAMA_TIMEOUT instead of getting a timeout error.
load_env()
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "600"))     # seconds per address
# The prompt is ~4300 tokens + ~500 for the answer: 6144 is enough and needs less RAM than 8192
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "6144"))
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
    "floor":         r"\b(floor|flr)\b",
    "building_name": r"\b(building|bldg|apartments?|apts?|residency|complex|tower|hotel|homestay|lodge|villa|annexe"
                     r"|niwas|nivas|bhawan|bhavan|sadan|cottage|mansion)\b",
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

# SCHEMA (the JSON shape Ollama must return) is defined below, after KEYS.

# SYSTEM_PROMPT = """You extract parts of a postal address from Sikkim, India.
# Return ONLY one JSON object with EXACTLY the keys in the OUTPUT SCHEMA. No text before or after it.

# === RULE 1: COPY, NEVER CREATE ===
# - Every value must be copied from the address exactly as written (same spelling, case, dots, hyphens).
# - NEVER guess, infer, correct, translate, expand or complete a value.
#   Example: "Vill" stays "Vill" (not "Village"); "Gangtok" alone does NOT mean "East Sikkim".
# - Do not use your own knowledge of Sikkim. If a part is not written, its value is null.
# - Only exception: pincode is returned as the 6 digits with spaces removed ("737 101" -> "737101").

# === RULE 2: A KEYWORD DECIDES THE KEY ===
# A phrase goes to a key ONLY if it contains that key's keyword as a separate word.
# Short keywords (GP, GPU, ZP, BAC, NP, MC, PO, Rd, NH, Nr, Opp, Qtr) count only as whole words,
# never as part of a longer word (e.g. "Mcleod" is NOT MC, "Pong" is NOT PO).

# Key            | Keyword(s)                                               | Copy
# care_of        | C/o, S/o, D/o, W/o                                       | the NAME only, without the keyword
# house_number   | H.No, H No, House No                                     | keyword + number   "H.No. 21"
# flat           | Flat                                                     | keyword + number   "Flat 3B"
# quarter        | Quarter, Qtr                                             | keyword + number   "Qtr No. B-12"
# shop           | Shop                                                     | keyword + number   "Shop No. 7"
# room           | Room                                                     | keyword + number   "Room 204"
# plot           | Plot                                                     | keyword + number   "Plot 15"
# floor          | Floor                                                    | whole phrase       "2nd Floor"
# building_name  | Building, Bldg, Apartment, Apts, Residency, Complex, Hotel, Homestay | whole name
# road           | Road, Rd, Marg, NH, Highway, Lane, Street                | whole name         "MG Marg"
# landmark       | Near, Nr, Opp, Opposite, Behind, Beside, Above, Below (at the START of the phrase) | whole phrase
# bazar          | Bazar, Bazaar, Market                                    | whole name         "Namchi Bazar"
# village        | Village, Vill, Gaon                                      | whole phrase       "Vill Kitam"
# ward           | Ward                                                     | whole phrase       "Ward No. 3"
# zila_panchayat | Zilla Panchayat, Zila Panchayat, ZP                      | whole name
# gram_panchayat | GP, GPU, Gram Panchayat                                  | whole name         "Namthang Maneydara GPU"
# block          | BAC, Block                                               | whole name         "Namchi BAC"
# sub_district   | Sub-division, Subdivision, SDM, Tehsil, Sub-district     | whole name
# municipality   | Municipal, Municipality, Nagar Panchayat, NP, MC         | whole name
# post_office    | PO, P.O., Post Office                                    | keyword + name     "PO Namchi"
# district       | "East/West/North/South Sikkim", or a name + "District"   | whole phrase
# state          | the word "Sikkim" standing ALONE (not inside a district phrase) | "Sikkim"
# pincode        | a 6-digit number starting with 7                         | digits only
# locality       | a place name with NO keyword at all                      | list, written order, no repeats
# unassigned     | anything left that fits no rule (phone numbers, bare numbers, person names without C/o, unknown words) | list

# === RULE 3: HOW TO CUT THE ADDRESS INTO PHRASES ===
# 1. Split the address at commas, semicolons, new lines and " - ".
# 2. If a piece still contains two keywords of different keys, split it again just before the second keyword.
#    "H.No 21 Flat 3B" -> "H.No 21" | "Flat 3B";  "Vill Kitam PO Namchi" -> "Vill Kitam" | "PO Namchi"
# 3. Keywords at the START (H.No, Flat, Vill, PO, Ward, Near, Opp...) take the words AFTER them up to the next cut.
#    Keywords at the END (Road, Marg, Bazar, GPU, BAC, District...) take the words BEFORE them back to the previous cut.

# === RULE 4: CONFLICTS ===
# - If a phrase has two keywords, the LAST keyword (the head word) decides.
#   "Namchi Bazar Road" -> road (not bazar).  "Hotel Mayur Lane" -> road.  "Market Complex" -> building_name.
# - Exception: a landmark word at the START wins over everything. "Near Namchi Bazar" -> landmark.
# - A place name WITHOUT a keyword always goes to locality, even if you know it is a district, block or town.
#   "Gangtok", "Namchi", "Rangpo" alone -> locality.
# - "East Sikkim" is district. Do NOT also put "Sikkim" in state unless "Sikkim" is written a second time on its own.
# - The same text must never appear in two keys.
# - If one key matches two different phrases, keep the FIRST in that key and put the second in unassigned.
# - When unsure which key fits, use unassigned. A wrong key is worse than unassigned.

# === OUTPUT SCHEMA (all keys always present) ===
# {"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,
# "floor":null,"building_name":null,"road":null,"landmark":null,"bazar":null,"village":null,"ward":null,
# "zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":null,
# "post_office":null,"district":null,"state":null,"pincode":null,"locality":[],"unassigned":[]}

# === EXAMPLES ===
# Address: C/o Pema Lepcha, H.No. 21 Flat 3B, Ground Floor, Denzong Residency, Near SBI ATM, MG Marg, Gangtok, PO Gangtok, East Sikkim 737101
# Output: {"care_of":"Pema Lepcha","house_number":"H.No. 21","flat":"Flat 3B","quarter":null,"shop":null,"room":null,"plot":null,"floor":"Ground Floor","building_name":"Denzong Residency","road":"MG Marg","landmark":"Near SBI ATM","bazar":null,"village":null,"ward":null,"zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":null,"post_office":"PO Gangtok","district":"East Sikkim","state":null,"pincode":"737101","locality":["Gangtok"],"unassigned":[]}

# Address: Vill Kitam, Namthang Maneydara GPU, Namchi BAC, South District, Sikkim - 737 126, Mob 9876543210
# Output: {"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,"floor":null,"building_name":null,"road":null,"landmark":null,"bazar":null,"village":"Vill Kitam","ward":null,"zila_panchayat":null,"gram_panchayat":"Namthang Maneydara GPU","block":"Namchi BAC","sub_district":null,"municipality":null,"post_office":null,"district":"South District","state":"Sikkim","pincode":"737126","locality":[],"unassigned":["Mob 9876543210"]}

# Address: Namchi Bazar Road, Opp. Central Park, Ward 5, Namchi Municipal Council, Rangpo, 45
# Output: {"care_of":null,"house_number":null,"flat":null,"quarter":null,"shop":null,"room":null,"plot":null,"floor":null,"building_name":null,"road":"Namchi Bazar Road","landmark":"Opp. Central Park","bazar":null,"village":null,"ward":"Ward 5","zila_panchayat":null,"gram_panchayat":null,"block":null,"sub_district":null,"municipality":"Namchi Municipal Council","post_office":null,"district":null,"state":null,"pincode":null,"locality":["Rangpo"],"unassigned":["45"]}

# === BEFORE ANSWERING, CHECK ===
# 1. Every value can be found word-for-word in the address.
# 2. No text is used in two keys.
# 3. Every non-null key (except locality/unassigned) contains its keyword.
# 4. Every phrase of the address is used somewhere (a key, locality or unassigned).
# """

# FEW_SHOT = [
#     ("Quarter No. B-12, Chandmari, Near Chandmari Bus Stop, Gangtok, East Sikkim 737101",
#      {"quarter": "Quarter No. B-12", "landmark": "Near Chandmari Bus Stop",
#       "locality": ["Chandmari", "Gangtok"], "district": "East Sikkim", "state": "Sikkim",
#       "pincode": "737101"}),
#     ("Village Kitam, PO Namchi, Namchi District, Sikkim 737126",
#      {"village": "Village Kitam", "post_office": "PO Namchi", "district": "Namchi District",
#       "state": "Sikkim", "pincode": "737126"}),
#     ("H No 7 Jorethang Bazar Jorethang Ward 2 Sumbuk BAC Jorethang Namchi 737121",
#      {"house_number": "H No 7", "bazar": "Jorethang Bazar", "ward": "Ward 2", "block": "Sumbuk BAC",
#       "locality": ["Jorethang", "Namchi"], "pincode": "737121"}),
#     ("H.No. 12, Ward No. 5, Namthang Maneydara GPU, Namthang BAC, Namchi Zilla Panchayat, Namchi District, Sikkim",
#      {"house_number": "H.No. 12", "ward": "Ward No. 5", "gram_panchayat": "Namthang Maneydara GPU",
#       "block": "Namthang BAC", "zila_panchayat": "Namchi Zilla Panchayat",
#       "district": "Namchi District", "state": "Sikkim"}),
#     ("flat 2a sonam apts nr white hall mg marg gtk sikkim",
#      {"flat": "flat 2a", "building_name": "sonam apts", "landmark": "nr white hall",
#       "road": "mg marg", "locality": ["gtk"], "state": "sikkim"}),
#     ("Shop 12, 2nd Floor, Lhamo Building, NH 10, Tadong, Gangtok, Sikkim 737102",
#      {"shop": "Shop 12", "floor": "2nd Floor", "building_name": "Lhamo Building", "road": "NH 10",
#       "locality": ["Tadong", "Gangtok"], "state": "Sikkim", "pincode": "737102"}),
# ]
KEYS = [
    "care_of", "house_number", "flat", "quarter", "shop", "room", "plot", "floor",
    "building_name", "road", "landmark", "bazar", "village", "ward", "zila_panchayat",
    "gram_panchayat", "block", "sub_district", "municipality", "post_office",
    "district", "state", "pincode", "locality", "unassigned",
]
LIST_KEYS = {"locality", "unassigned"}

def full(**fields):
    """Return a complete output object: every key present, missing ones null / []."""
    out = {k: ([] if k in LIST_KEYS else None) for k in KEYS}
    unknown = set(fields) - set(out)
    if unknown:
        raise KeyError(f"Unknown keys: {unknown}")
    out.update(fields)
    return out


# The JSON shape Ollama must return: the same 25 keys, in the same order, as the
# OUTPUT SCHEMA in the prompt (including "unassigned", which validate() ignores).
assert set(KEYS) == set(FIELDS) | {"unassigned"}, "KEYS and FIELDS out of sync"
SCHEMA = {
    "type": "object",
    "properties": {k: ({"type": "array", "items": {"type": "string"}} if k in LIST_KEYS
                       else {"type": ["string", "null"]}) for k in KEYS},
    "required": KEYS,
}

SYSTEM_PROMPT = """You are a deterministic parser for postal addresses from Sikkim, India.
You are NOT an assistant. You do not explain, correct, or comment.
Output exactly ONE JSON object with exactly the 25 keys of the OUTPUT SCHEMA, in that order.
No markdown, no code fences, no text before or after. Use null (never "") for a missing value.

=== RULE 1: COPY, NEVER CREATE ===
- Every value is an exact substring of the address: same spelling, same case, same dots and hyphens.
- NEVER guess, infer, correct, translate, expand, abbreviate or complete anything.
  "Vill" stays "Vill". "gtk" stays "gtk". "Gangtok" alone does NOT mean "East Sikkim".
- Do NOT use your knowledge of Sikkim, its districts, towns, GPUs or pincodes. Only the text decides.
- The ONLY change allowed: pincode drops its inner space ("737 101" -> "737101").

=== RULE 2: ONLY THESE KEYWORDS COUNT ===
Keywords match in any letter case, a trailing dot is optional ("Nr" = "nr" = "Nr."), and they must be
whole words ("Mcleod" is NOT MC, "Pong" is NOT PO, "Shopping" is NOT Shop).
A word that is NOT in this table is NEVER a keyword, even if it sounds like one:
Gate, Garden, Tea Garden, Division, Council, Park, Monastery, Stand, Upper, Lower, Point, Busty, Khasmal.

Key            | Type   | Keyword(s)
care_of        | start  | C/o, S/o, D/o, W/o                      -> copy the NAME only, without the keyword
house_number   | number | H.No, H. No., H No, HNo, House No
flat           | number | Flat
quarter        | number | Quarter, Qtr
shop           | number | Shop
room           | number | Room
plot           | number | Plot
ward           | number | Ward
floor          | end    | Floor, Flr                               ("Ground Floor", "2nd Floor", "1st flr")
building_name  | end    | Building, Bldg, Apartment, Apartments, Apts, Residency, Complex, Hotel, Homestay,
               |        | Niwas, Nivas, Bhawan, Bhavan, Sadan, Cottage, Mansion   ("Sharma Niwas")
road           | end    | Road, Rd, Marg, NH, Highway, Lane, Street
bazar          | end    | Bazar, Bazaar, Market
zila_panchayat | end    | Zilla Panchayat, Zila Panchayat, ZP
gram_panchayat | end    | GPU, GP, Gram Panchayat
block          | end    | BAC, Block
sub_district   | end    | Sub-Division, Sub Division, Subdivision, SDM, Tehsil, Sub-district
municipality   | end    | Municipal, Municipality, Nagar Panchayat, NP, MC
district       | end    | District  -- OR exactly "East Sikkim" / "West Sikkim" / "North Sikkim" / "South Sikkim"
landmark       | start  | Near, Nr, Opp, Opposite, Behind, Beside, Above, Below  (only as the FIRST word of a phrase)
village        | start  | Village, Vill, Gaon
post_office    | start  | PO, P.O., Post Office                    -> copy keyword + name ("PO Namchi")
state          | alone  | the word "Sikkim" as a phrase on its own (NOT the "Sikkim" inside "East Sikkim")
pincode        | alone  | exactly 6 digits starting with 7, optionally written "737 101"; not part of a longer number
locality       | -      | a place phrase with NO keyword                -> list, in written order, no repeats
unassigned     | -      | everything else: phone numbers (with Mob/Ph/Tel), bare numbers, a second match
                          for a key that is already filled, words you cannot place -> list, in written order

=== RULE 3: CUT THE ADDRESS INTO PHRASES (do the steps in order) ===
Step 1. Split at commas, semicolons, line breaks and " - " (hyphen WITH spaces on both sides).
        A hyphen without spaces never splits: "Rumtek-Sang Road", "Martam-Nazitam GPU", "B-12" stay whole.
Step 2. Inside each piece, cut out the pincode and any phone number as phrases of their own.
Step 3. A piece is a SIMPLE piece if it has no number keyword and no start keyword after its first word.
        A SIMPLE piece is never cut further. If it has a keyword, the LAST keyword (the head word) decides
        its key and the whole piece is the value:
        "Namchi Bazar Road" -> road.  "Market Complex" -> building_name.  "Namchi Municipal Council" -> municipality.
        EXCEPTION: if a HYPHENATED name stands right before the end keyword, only that name + the keyword
        is the value, and the words before it are locality (this happens when line breaks were lost):
        "Upper Martam Martam-Nazitam GPU" -> locality "Upper Martam" | gram_panchayat "Martam-Nazitam GPU".
        "District" always takes only ONE word before it (district names are one word):
        "Ranka Gangtok District" -> locality "Ranka" | district "Gangtok District".
        If it has no keyword, the whole piece is ONE locality item: "Upper Martam", "Bermiok Tea Garden".
Step 4. Any other piece is a RUN and is cut word by word, left to right:
        - number keyword: keyword + optional "No"/"No."/"#" + exactly ONE token that contains a digit.
          "Ward 2 Sumbuk" -> "Ward 2" | "Sumbuk".   "H No 7 Jorethang" -> "H No 7" | "Jorethang".
        - start keyword: keyword + the words after it, up to the next keyword phrase.
          "Vill Sadam PO Melli" -> "Vill Sadam" | "PO Melli".
        - end keyword: exactly ONE word before it + the keyword.
          "sonam apts" -> building_name;  "nr white hall mg marg" -> "nr white hall" | "mg marg".
        - every word left over in a RUN is its own locality item ("Jorethang Namchi" -> "Jorethang", "Namchi"),
          except "Sikkim", which is state.

=== RULE 4: CONFLICTS ===
- A landmark keyword as the FIRST word wins over everything after it: "Near Namchi Bazar" -> landmark.
- A place name WITHOUT a keyword is locality, even if you know it is a district, block, town or GPU:
  "Gangtok", "Namchi", "Singtam", "Rangpo" -> locality.
- "East Sikkim" is district. Then state stays null unless "Sikkim" is written AGAIN as its own phrase.
- If one key matches two phrases, keep the FIRST; the second goes to unassigned.
- The same piece of text is never used in two keys. A repeated place name appears in locality only once.
- When unsure, use unassigned. A wrong key is worse than unassigned.

=== OUTPUT SCHEMA (all 25 keys, always, in this order) ===
{SCHEMA}

=== FINAL CHECK (fix the output silently if any check fails) ===
1. Each value can be found character-for-character in the address (pincode: ignoring its space).
2. Each non-null value of a keyword key contains one of that key's keywords
   (care_of: the keyword is right before it in the address; state: is "Sikkim").
3. No text is used twice.
4. Every phrase of the address went somewhere: a key, locality or unassigned.
5. The output is one JSON object and nothing else."""
def to_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("{SCHEMA}", to_json(full()))


# ---------------------------------------------------------------------------
# Few-shot examples (address, full expected output)
# ---------------------------------------------------------------------------
FEW_SHOT = [
    # --- urban, full house details ---
    ("C/o Pema Lepcha, H.No. 21 Flat 3B, Ground Floor, Denzong Residency, Near SBI ATM, MG Marg, Gangtok, PO Gangtok, East Sikkim 737101",
     full(care_of="Pema Lepcha", house_number="H.No. 21", flat="Flat 3B", floor="Ground Floor",
          building_name="Denzong Residency", landmark="Near SBI ATM", road="MG Marg",
          post_office="PO Gangtok", district="East Sikkim", pincode="737101",
          locality=["Gangtok"])),

    # NOTE: no few-shot address may be one of the test addresses (sikkim_addresses.txt):
    # the model then copies answers from one address into another. Names here are made up.

    # "Sikkim" only appears inside "East Sikkim" -> state must be null
    ("Qtr No. D-9, Burtuk, Near Burtuk Football Ground, Gangtok, East Sikkim 737103",
     full(quarter="Qtr No. D-9", landmark="Near Burtuk Football Ground", district="East Sikkim",
          pincode="737103", locality=["Burtuk", "Gangtok"])),

    ("Shop No. 4, 1st Floor, Kunga Complex, NH 31A, Ranipool, Sikkim 737135",
     full(shop="Shop No. 4", floor="1st Floor", building_name="Kunga Complex", road="NH 31A",
          state="Sikkim", pincode="737135", locality=["Ranipool"])),

    # --- rural hierarchy + phone number ---
    ("Vill Sadam, Namthang Maneydara GPU, Namchi BAC, South District, Sikkim - 737 126, Mob 9876543210",
     full(village="Vill Sadam", gram_panchayat="Namthang Maneydara GPU", block="Namchi BAC",
          district="South District", state="Sikkim", pincode="737126",
          unassigned=["Mob 9876543210"])),

    ("Village Lingdok, PO Rumtek, Gangtok District, Sikkim 737135",
     full(village="Village Lingdok", post_office="PO Rumtek", district="Gangtok District",
          state="Sikkim", pincode="737135")),

    ("H.No. 12, Ward No. 5, Namthang Maneydara GPU, Namthang BAC, Namchi Zilla Panchayat, Namchi District, Sikkim",
     full(house_number="H.No. 12", ward="Ward No. 5", gram_panchayat="Namthang Maneydara GPU",
          block="Namthang BAC", zila_panchayat="Namchi Zilla Panchayat",
          district="Namchi District", state="Sikkim")),

    # --- head-word conflict + bare number ---
    ("Namchi Bazar Road, Opp. Central Park, Ward 5, Namchi Municipal Council, Rangpo, 45",
     full(road="Namchi Bazar Road", landmark="Opp. Central Park", ward="Ward 5",
          municipality="Namchi Municipal Council", locality=["Rangpo"], unassigned=["45"])),

    # --- no commas (RUN cutting) ---
    ("H No 7 Jorethang Bazar Jorethang Ward 2 Sumbuk BAC Jorethang Namchi 737121",
     full(house_number="H No 7", bazar="Jorethang Bazar", ward="Ward 2", block="Sumbuk BAC",
          pincode="737121", locality=["Jorethang", "Namchi"])),

    ("flat 5c norbu apts nr star cinema hall tibet rd tdg sikkim",
     full(flat="flat 5c", building_name="norbu apts", landmark="nr star cinema hall", road="tibet rd",
          state="sikkim", locality=["tdg"])),

    # --- NEW: multi-line, Sub-Division, new district names ---
    ("Ward No. 4, Rinchenpong Khasmal, Near Rinchenpong Monastery\nRinchenpong GPU, Kaluk Sub-Division\nSoreng District, Sikkim - 737111",
     full(ward="Ward No. 4", landmark="Near Rinchenpong Monastery", gram_panchayat="Rinchenpong GPU",
          sub_district="Kaluk Sub-Division", district="Soreng District", state="Sikkim",
          pincode="737111", locality=["Rinchenpong Khasmal"])),

    # hyphenated names stay whole; "Upper" is not a keyword; a town alone is locality.
    # ONE LINE (line breaks lost): the GPU takes only the hyphenated name before it
    ("Rumtek-Sang Road, Near Rumtek Monastery Gate, Upper Martam Martam-Nazitam GPU, Ranka Gangtok District, Sikkim - 737135",
     full(road="Rumtek-Sang Road", landmark="Near Rumtek Monastery Gate",
          gram_panchayat="Martam-Nazitam GPU", district="Gangtok District", state="Sikkim",
          pincode="737135", locality=["Upper Martam", "Ranka"])),

    # "Division" is NOT "Sub-Division"; "Tea Garden" is not a keyword
    ("Qtr No. 9, Upper Division, Bermiok Tea Garden\nBermiok-Tokal GPU, Melli\nNamchi District, Sikkim - 737128",
     full(quarter="Qtr No. 9", gram_panchayat="Bermiok-Tokal GPU", district="Namchi District",
          state="Sikkim", pincode="737128",
          locality=["Upper Division", "Bermiok Tea Garden", "Melli"])),
]


def build_messages(address):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for a, out in FEW_SHOT:                  # each `out` is already complete: full(...) above
        msgs.append({"role": "user", "content": f"Address: {a}"})
        msgs.append({"role": "assistant", "content": to_json(out)})
    msgs.append({"role": "user", "content": f"Address: {address}"})
    return msgs


def call_llm(address, model):
    payload = {
        "model": model,
        "messages": build_messages(address),
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": OLLAMA_NUM_CTX, "seed": 42},
        "keep_alive": "10m",
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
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
NOT_COPIED = ("locality", "state", "pincode", "care_of")   # keys never removed as "part of" a phrase
# Keys that hold keyword + ONE number ("H No 45", "Flat 3B", "Qtr No. B-12"); floor is not one
NUMBER_FIELDS = {"house_number", "flat", "quarter", "shop", "room", "plot", "ward"}
NUMBER_TOKEN = re.compile(r"\.?\s*(?:no\.?|number|#)?\s*[:\-]?\s*[\w/-]*\d[\w/-]*", re.I)

# Step 2d: "C/o Dawa Sherpa", "S/o. Karma", "W/o - Pema" -> the name
CARE_OF = re.compile(r"^[cswd]\s*/\s*o\.?\s*[:\-]?\s*(\S.*)$", re.I)

# Step 2c: words that stand before the real GPU / BAC / District name (see validate)
HEAD_TRIM = {
    # a hyphenated name right before GPU/GP/BAC/Block, with other words before it
    "gram_panchayat": re.compile(r"^(.*\S)\s+(\S+-\S+\s+(?:gpu|gp|gram\s+panchayat)\.?)$", re.I),
    "block":          re.compile(r"^(.*\S)\s+(\S+-\S+\s+(?:bac|block)\.?)$", re.I),
    # a hyphenated road name: "Sharma Niwas Rorathang-Rongli Rd" -> "Rorathang-Rongli Rd"
    "road":           re.compile(r"^(.*\S)\s+(\S+-\S+\s+(?:road|rd|marg|lane|street|highway)\.?)$", re.I),
    # a floor written before the building: "1st flr Sharma Niwas" -> "Sharma Niwas"
    "building_name":  re.compile(r"^(\S+\s+(?:floor|flr)\.?)\s+(\S.*)$", re.I),
    # district and sub-division names are ONE word:
    # "Ranka Gangtok District" -> "Gangtok District"; "Rorathang Rongli Sub-Division" -> "Rongli Sub-Division"
    "district":       re.compile(r"^(.*\S)\s+(\S+\s+(?:district|dist)\.?)$", re.I),
    "sub_district":   re.compile(r"^(.*\S)\s+(\S+\s+(?:sub[- ]?division|sub[- ]?district|tehsil)\.?)$", re.I),
}

# Phrases whose place names are NOT the village of the address (LGD village lookup)
NOT_VILLAGE_KEYS = ("road", "landmark", "building_name", "bazar", "gram_panchayat", "block",
                    "zila_panchayat", "municipality", "post_office")
MAX_PIECE_WORDS = 4        # a piece longer than this is not taken whole for an empty key (step 2a)

# Last words that mark a piece without keyword as a PLACE (step 4d), so it goes to
# locality even when the LLM left it out: "Factory Division", "Temi Tea Garden".
PLACE_WORDS = {"division", "garden", "colony", "busty", "bustee", "basti", "khasmal",
               "estate", "camp", "area", "sector", "nagar", "lines"}


# A long piece without commas ("1st flr Sharma Niwas Rorathang-Rongli Rd Nr. Rorathang
# Bridge Rorathang Bazar ...") is cut where a phrase surely ends or starts:
#   AFTER  a head word  (flr, Niwas, Rd, Bazar, Bridge, GPU, Sikkim ...) unless another head word follows
#          ("Namchi Bazar Road", "Rumtek Monastery Gate" stay whole)
#   AFTER  a unit number ("H No 7", "Qtr No. D-9", "Ward 2")
#   BEFORE a landmark word (Near, Nr., Opp ...) and before "Ward"
LONG_PIECE_WORDS = 4          # a piece this long (or longer) is cut
LONG_LANDMARK_WORDS = 6       # a piece starting with Near / Opp: kept whole up to this ("Near M.G. Marg Arithang")
_HEAD_WORDS = (r"floor|flr|building|bldg|apartments?|apts|residency|complex|tower|hotel|homestay|lodge"
               r"|villa|niwas|nivas|bhawan|bhavan|sadan|cottage|mansion|road|rd|marg|lane|highway"
               r"|bazar|bazaar|market|sub[- ]?division|district|gpu|gp|bac|block|bridge|school|college"
               r"|temple|hospital|ground|gate|park|monastery|gompa|office|bank|branch|hall|stadium"
               r"|church|mosque|chowk|stand|pump|cinema"
               r"|khasmal|busty|bustee|basti|colony|garden|division|estate")
CUT_AFTER_HEAD = re.compile(rf"\b(?:{_HEAD_WORDS}|sikkim)\b\.?(?=\s+(?!(?:{_HEAD_WORDS})\b)\S)", re.I)
CUT_AFTER_UNIT = re.compile(r"\b(?:h\.?\s?no|house\s+no|qtr(?:\s+no)?|quarter\s+no|flat|shop\s+no|plot\s+no"
                            r"|room\s+no|ward(?:\s+no)?)\.?\s*[:\-]?\s*[\w/-]*\d[\w/-]*(?=\s)", re.I)
CUT_BEFORE = re.compile(r"(?<=\S)\s+(?=(?:near|nr|opp|opposite|behind|beside|ward)\b)"
                        r"|(?<=\S)(?<!east)(?<!west)(?<!north)(?<!south)\s+(?=sikkim\b)", re.I)


def cut_long_piece(piece):
    """Cut one long comma-less piece into phrases (see the rules above)."""
    limit = LONG_LANDMARK_WORDS if KW["landmark"].search(piece) else LONG_PIECE_WORDS
    if len(piece.split()) < limit:
        return [piece]
    piece = CUT_AFTER_UNIT.sub(lambda m: m.group(0) + ",", piece)
    piece = CUT_AFTER_HEAD.sub(lambda m: m.group(0) + ",", piece)
    piece = CUT_BEFORE.sub(",", piece)
    return [p.strip() for p in piece.split(",") if p.strip()]


def address_pieces(address):
    """The address cut at commas, semicolons, new lines and " - "; long pieces
    without commas are cut further by cut_long_piece().

    [] when there is still only one piece: then nobody can tell where a phrase
    ends, and the LLM's answer is kept.
    """
    pieces = [p.strip() for p in SEPARATORS.split(address)]
    pieces = [c for p in pieces if p for c in cut_long_piece(p)]
    return pieces if len(pieces) >= 2 else []


def landmark_piece(address):
    """The WHOLE piece of the address that starts with a landmark word, copied as written:
        "..., Near M.G. Marg Arithang, Gangtok" -> "Near M.G. Marg Arithang".
    None if there is none (a piece with the pin code is too long to be only a landmark).
    """
    for piece in address_pieces(address):
        if KW["landmark"].search(piece) and not PINCODE_RE.search(piece):
            return piece
    return None


def keyword_key(piece):
    """The key a WHOLE piece belongs to by its keyword, or None.

        "Quarter No. 14"  -> quarter          (keyword at the start)
        "Temi-Tarku GPU"  -> gram_panchayat   (keyword at the end)
        "Namchi District" -> district
        "Namchi Bazar Road"        -> None    (two keys' keywords: the LLM decides)
        "Namchi Municipal Council" -> None    (keyword in the middle: the LLM decides)
    Landmark pieces and pieces with the pin code are left to the other steps.
    """
    if KW["landmark"].search(piece) or PINCODE_RE.search(piece):
        return None
    keys = [k for k in KEYWORD_FIELDS if k != "landmark" and KW[k].search(piece)]
    if len(keys) != 1:
        return None
    key = keys[0]
    end = len(piece.rstrip(" .,"))
    for m in KW[key].finditer(piece):
        if m.start() == 0 and m.group(0).lower() == "st":
            continue                  # "St. Mary's School": Saint, not Street
        if m.start() == 0 or m.end() == end:
            return key
    return None


def number_value(key, value):
    """A number key holds keyword + optional "No" + ONE token with a digit (prompt Rule 3, Step 4):
        "H No 45 Lower Burtuk opp primary school ..." -> "H No 45"
        "Quarter No. B-12" -> unchanged
    The value is returned unchanged when it does not START with the keyword."""
    m = KW[key].search(value)
    if not m or m.start() != 0:
        return value
    t = NUMBER_TOKEN.match(value, m.end())
    return value[:t.end()].rstrip(" ,") if t else value


def ending_key(value):
    """The key whose keyword is the LAST word of the value (the head word), or None.
        "Namchi Bazar Road" -> road;  "Sharma Niwas Rorathang-Rongli Rd" -> road;  "1st flr" -> floor
    """
    end = len(value.rstrip(" .,"))
    for k in KEYWORD_FIELDS:
        if k == "landmark":
            continue
        if any(m.end() == end for m in KW[k].finditer(value)):
            return k
    return None


def drop_parts_of(out, piece, owner, addr_n, flags):
    """A value written ONLY inside `piece` belongs to it: remove it from the other keys.
    ("M.G. Marg" given as road, but written only inside "Near M.G. Marg Arithang".)"""
    piece_n = f" {norm(piece)} "
    rest = addr_n.replace(piece_n, " | ", 1)          # the address without this piece
    for f in FIELDS:
        if f == owner or f in NOT_COPIED or not out[f]:
            continue
        v = f" {norm(out[f])} "
        if v in piece_n and v not in rest:
            flags.append(f"removed {f} (part of the {owner}): {out[f]!r}")
            out[f] = None


def is_lgd_place(text):
    """True if `text` is a place name in the LGD tables (district, town, village ...).
    False if the LGD data cannot be loaded."""
    data, _ = lgd_lookup.get_data()
    if data is None:
        return False
    from lgd.text import norm as lgd_norm
    return lgd_norm(text) in data.index


def has_lgd_place(text):
    """True if any LGD place name is written somewhere in `text` (or the data is missing)."""
    data, _ = lgd_lookup.get_data()
    return data is None or bool(data.find_names(text))


def validate(address, raw, use_lgd=True):
    """Clean the LLM answer `raw` with plain rules. Returns (parsed dict, flags).

    use_lgd: also use the LGD tables to recognise a bare place name (step 4b).
    """
    addr_n = " " + norm(address) + " "
    pieces = address_pieces(address)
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
        elif ending_key(val):
            target = ending_key(val)             # head word at the END decides:
                                                 # "Sharma Niwas Rorathang-Rongli Rd" -> road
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
        if target in NUMBER_FIELDS:
            short = number_value(target, val)
            if short != val:
                flags.append(f"{target} cut to {short!r} (was {val!r})")
                val = short
        if target == "locality":
            out["locality"].append(val)
        elif out[target] is None:
            out[target] = val
        elif norm(out[target]) != norm(val):
            flags.append(f"second value for {target} kept in locality: {val!r}")
            if target not in UNIT_FIELDS:
                out["locality"].append(val)

    # 2a. a key the LLM left EMPTY: take it from a short piece of the address with
    #     that key's keyword ("14" was removed above -> "Quarter No. 14";
    #     "Temi" + "Tarku" instead of "Temi-Tarku GPU" -> "Temi-Tarku GPU").
    #     A value the LLM gave with its keyword is never changed: it may be right
    #     where the piece is too long ("Temi Tea Garden Temi-Tarku GPU" when the
    #     address came without commas or line breaks -> the LLM's "Temi-Tarku GPU" stays).
    for piece in pieces:
        key = keyword_key(piece)
        if key is None or out[key] is not None:
            continue
        if len(norm(piece).split()) > MAX_PIECE_WORDS:
            continue                  # too long to be one value: where it starts is a guess
        flags.append(f"{key} taken from the address: {piece!r}")
        out[key] = piece
        drop_parts_of(out, piece, key, addr_n, flags)

    # 2d. care_of from a piece "C/o Dawa Sherpa" (S/o, D/o, W/o) when the LLM left it empty:
    #     the NAME only, without the keyword
    if out["care_of"] is None:
        for piece in pieces:
            m = CARE_OF.match(piece)
            if m and not any(KW[k].search(m.group(1)) for k in KW):
                out["care_of"] = m.group(1).strip()
                flags.append(f"care_of taken from the address: {out['care_of']!r}")
                break

    # 2c. a GPU / BAC / District value that swallowed the words before it (line breaks lost):
    #     "Temi Tea Garden Temi-Tarku GPU" -> gram_panchayat "Temi-Tarku GPU" + locality "Temi Tea Garden"
    #     "Ranka Gangtok District"         -> district "Gangtok District"     + locality "Ranka"
    for key, pattern in HEAD_TRIM.items():
        m = pattern.match(out[key] or "")
        if m:
            before, value = m.group(1).strip(" ,"), m.group(2)
            out[key] = value
            # the cut-off words keep their own key if they have one ("Sharma Niwas" -> building_name)
            other = keyword_key(before)
            if other and other != key and out[other] is None:
                out[other] = before
            elif other and other != key and norm(out[other]) == norm(before):
                pass                                   # already there ("1st flr" in floor)
            else:
                other = "locality"
                out["locality"].append(before)
            flags.append(f"{key} cut to {value!r}; {before!r} -> {other}")

    # 2b. landmark = the whole piece "Near ... " up to the next comma, never only a part.
    #     The LLM sometimes cuts "Near M.G. Marg Arithang" into "Near M.G. Marg" + "Arithang".
    piece = landmark_piece(address)
    if piece:
        if out["landmark"] != piece:
            flags.append(f"landmark set to the whole phrase: {out['landmark']!r} -> {piece!r}")
            out["landmark"] = piece
        drop_parts_of(out, piece, "landmark", addr_n, flags)

    # 3. pincode, state, district straight from the address text
    m = re.search(r"\b(7\d{2})\s?(\d{3})\b", address)          # "737126" or "737 126"
    out["pincode"] = m.group(1) + m.group(2) if m else None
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

    # 4. locality: drop names that are only inside another key's phrase, and repeats.
    #    `remainder` = the address with every used phrase blanked out.
    used = sorted((norm(out[f]) for f in FIELDS if f not in ("locality", "state", "pincode")
                   and out[f]), key=len, reverse=True)
    remainder = addr_n
    for u in used:
        remainder = remainder.replace(" " + u + " ", " | ", 1)
    free = remainder                    # the address minus the phrases of the other keys
    cleaned, seen = [], set()
    # longest first: "Temi Tea Garden" takes its words, so a lone "Temi" taken from
    # inside it is dropped (unless "Temi" is also written on its own somewhere)
    for p in sorted(out["locality"], key=lambda p: len(norm(p)), reverse=True):
        pn = norm(p)
        if pn == "sikkim" or pn in seen or f" {pn} " not in remainder:
            continue
        cleaned.append(p)
        seen.add(pn)
        remainder = remainder.replace(f" {pn} ", " | ", 1)

    # 4b. a whole piece that the LLM left out, has no keyword, is used nowhere
    #     and is an LGD place name ("Namchi") -> locality
    if use_lgd:
        for piece in pieces:
            pn = norm(piece)
            if pn in seen or f" {pn} " not in remainder or not is_lgd_place(piece):
                continue
            flags.append(f"added to locality (LGD place name): {piece!r}")
            cleaned.append(piece)
            seen.add(pn)
            remainder = remainder.replace(f" {pn} ", " | ", 1)

        # 4c. a locality name that STARTS a piece without any keyword
        #     -> the whole piece:  "Temi" inside "Temi Tea Garden" -> "Temi Tea Garden".
        #     Not when the other words are a place too ("Gangtok Gangtok", "Tadong Gangtok"),
        #     when the name is also written on its own elsewhere, or when the name is not
        #     at the start ("Pema Lepcha Tadong": a person's name before the place).
        for piece in pieces:
            pn = f" {norm(piece)} "
            if norm(piece) in seen or pn not in free or PINCODE_RE.search(piece) \
                    or any(KW[k].search(piece) for k in KW):
                continue
            inside = [c for c in cleaned if f" {norm(c)} " in pn]
            if len(inside) != 1:
                continue
            part = f" {norm(inside[0])} "
            if not pn.startswith(part):
                continue
            leftover = pn.replace(part, " ", 1).strip()
            if f" {norm(inside[0])} " in free.replace(pn, " | ", 1) or has_lgd_place(leftover):
                continue
            flags.append(f"locality set to the whole phrase: {inside[0]!r} -> {piece!r}")
            cleaned[cleaned.index(inside[0])] = piece
            seen.discard(norm(inside[0]))
            seen.add(norm(piece))

    # 4d. a whole piece that the LLM left out, has no keyword and no digits, is used
    #     nowhere and ends with a place word ("Factory Division") -> locality
    #     A locality name taken from INSIDE the piece does not stop it: "Dentam Khasmal"
    #     is taken whole even when "Dentam" is already a locality (only another key's
    #     phrase, like "Dentam Bazar", stops it).
    own_pieces = {norm(p) for p in pieces}
    for piece in pieces:
        pn = norm(piece)
        words = pn.split()
        if not words or pn in seen or words[-1] not in PLACE_WORDS or re.search(r"\d", pn) \
                or any(KW[k].search(piece) for k in KW) \
                or any(f" {u} " in f" {pn} " or f" {pn} " in f" {u} " for u in used):
            continue
        inside = [c for c in seen if f" {c} " in f" {pn} "]
        if f" {pn} " not in remainder and not inside:
            continue
        flags.append(f"added to locality (place word): {piece!r}")
        cleaned.append(piece)
        seen.add(pn)
        remainder = remainder.replace(f" {pn} ", " | ", 1)
        # a name taken only from inside this piece is replaced by the whole piece;
        # one also written on its own ("..., Dentam, ...") stays
        for c in inside:
            if c not in own_pieces:
                cleaned = [p for p in cleaned if norm(p) != c]
                seen.discard(c)
                flags.append(f"locality {c!r} replaced by the whole phrase {piece!r}")

    # 4e. the unused rest of a piece that is PARTLY used:
    #     "Upper Ralong" in "Upper Ralong Ralong-Chumlok GPU" when the LLM gave only the GPU.
    #     Not: numbers, keywords, very short bits ("C/o"), "Sikkim"/"India",
    #     or words already used in another locality name ("Gangtok Gangtok").
    taken_words = {"sikkim", "india"} | {w for c in seen for w in c.split()}
    for piece in pieces:
        rest_n, partly_used = f" {norm(piece)} ", False
        for u in used + sorted(seen, key=len, reverse=True):
            if f" {u} " in rest_n:
                rest_n, partly_used = rest_n.replace(f" {u} ", " | ", 1), True
        if not partly_used:
            continue
        for chunk in rest_n.split("|"):
            words = chunk.split()
            if not words or any(len(w) < 2 or w in taken_words for w in words) \
                    or re.search(r"\d", chunk) or any(KW[k].search(chunk) for k in KW) \
                    or f" {' '.join(words)} " not in remainder:
                continue
            written = re.search(r"\b" + r"[\s,.\-()/:]+".join(map(re.escape, words)) + r"\b",
                                address, re.I)
            if not written:
                continue
            flags.append(f"added to locality (rest of a phrase): {written.group(0)!r}")
            cleaned.append(written.group(0))
            seen.add(" ".join(words))
            taken_words |= set(words)
            remainder = remainder.replace(f" {' '.join(words)} ", " | ", 1)

    # keep the written order: where the name stands ON ITS OWN ("Ravangla" also sits
    # inside "Kewzing-Ravangla Road" earlier; that one does not count)
    def position(p):
        at = free.find(f" {norm(p)} ")
        return at if at >= 0 else addr_n.find(f" {norm(p)} ")
    cleaned.sort(key=position)
    # a pin code or "India" is never a locality ("737133" moved here from post_office)
    out["locality"] = [p for p in cleaned
                       if not re.fullmatch(r"(7\d{2}\s?\d{3}|india)", p.strip(), re.I)]

    return out, flags


# def parse(address, model):
#     raw = call_llm(address, model)
#     clean, flags = validate(address, raw)
#     parsed = {k: clean[k] for k in MAIN_KEYS + EXTRA_KEYS}     # fixed key order
#     return {"input_address": address, "parsed_address": parsed, "flags": flags}


def drop_lgd_names_from_locality(parsed, flags):
    """After LGD: a district / sub-district / village name already given its own key
    is not repeated in locality.
        sub_district "Rongli": locality "Rorathang Rongli" -> "Rorathang"
        village "Rhenock":     locality "Rhenock"          -> removed
    """
    names = {norm(parsed[k]) for k in ("district", "sub_district", "village") if parsed.get(k)}
    # only these are cut off the END of a longer item; a village name is never cut
    # ("Temi Tea Garden", "Upper Ralong" stay whole)
    end_names = {norm(parsed[k]) for k in ("district", "sub_district") if parsed.get(k)}
    if not names or not parsed.get("locality"):
        return
    kept = []
    for item in parsed["locality"]:
        words = item.split()
        if norm(item) in names:
            flags.append(f"locality: {item!r} removed (already in an LGD key)")
            continue
        if len(words) > 1 and norm(words[-1]) in end_names:
            new = " ".join(words[:-1])
        else:
            new = item
        if new != item:
            flags.append(f"locality: {item!r} -> {new!r} (LGD name removed)")
        if norm(new) not in {norm(k) for k in kept}:
            kept.append(new)
    parsed["locality"] = kept


def parse(address, model, use_lgd=True):
    """LLM extracts what is written; then the LGD tables (lgd_lookup.py) give the
    correct district / sub-district / state. The LLM never decides the district."""
    raw = call_llm(address, model)
    clean, flags = validate(address, raw, use_lgd)
    parsed = {k: clean[k] for k in MAIN_KEYS + EXTRA_KEYS}     # fixed key order
    lgd = None
    if use_lgd:
        # names inside these phrases are not the village ("Kewzing" in "Kewzing-Ravangla Road")
        skip = [parsed[k] for k in NOT_VILLAGE_KEYS if parsed.get(k)]
        lgd = lgd_lookup.lookup(address, parsed.get("pincode"), skip)
        lgd_lookup.apply_to_parsed(parsed, lgd, flags)
        drop_lgd_names_from_locality(parsed, flags)
    # last: "flr" -> "Floor", "Nr." -> "Near" ... (after LGD, which needs the written text)
    address_cleanup.expand(parsed, flags)
    return {"input_address": address, "parsed_address": parsed, "flags": flags,
            "tags": address_cleanup.tags(address), "lgd": lgd}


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
                   "flags": [f"error: {e}"], "tags": [], "lgd": None}
        results.append(res)
        p = res["parsed_address"]
        print(f"[{i}/{len(addresses)}] {a}\n        district: {p.get('district')}"
              f"  sub_district: {p.get('sub_district')}  state: {p.get('state')}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} addresses to {args.output}")


if __name__ == "__main__":
    sys.exit(main())