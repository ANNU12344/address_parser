"""
Fixed settings of the LGD lookup: state, name lists and ranking rules.

Change values here (for example, add a misspelling to ALIASES);
the logic in the other files does not need to change.
"""
import re

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
STATE_CODE = 11
STATE_NAME = "Sikkim"
STATE_PIN_PREFIX = "737"          # every Sikkim pin code starts with 737

# If the database could not be read, wait this many seconds before trying again
# (so a down database is not hit on every single address).
RETRY_AFTER_SEC = 60

# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
# Old district names (before the 2021 split) -> today's districts.
# "East Sikkim" now means Gangtok OR Pakyong, so it points to both.
OLD_DISTRICT_NAMES = {
    "east":  ["Gangtok", "Pakyong"],
    "west":  ["Gyalshing", "Soreng"],
    "north": ["Mangan"],
    "south": ["Namchi"],
}

# Short forms, old spellings and common misspellings -> LGD spelling.
# Rules: lower case, ONE word on each side.
ALIASES = {
    # short forms / old spellings
    "gtk": "gangtok",
    "geyzing": "gyalshing",
    "gezing": "gyalshing",
    "rabongla": "ravangla",
    "ravongla": "ravangla",
    # common misspellings
    "gangtock": "gangtok",
    "jorthang": "jorethang",
    "gyalsing": "gyalshing",
}

# LGD names that are ordinary words in an address: never used as evidence.
IGNORE_NAMES = {"sikkim", "nagar panchayat", "gp", "np"}

# Names shorter than this are ignored (too likely to match by chance).
MIN_NAME_LEN = 3

# Endings of town names that people usually leave out:
# "Gyalshing Nagar Panchayat" is written as just "Gyalshing".
TOWN_SUFFIX = re.compile(
    r"\s+(nagar panchayat|municipal council|municipal corporation|np|m corp|gp)$")

# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
# How precise each kind of name is. Lower number = more precise.
# Used only to break a tie in the voting.
# ("East Sikkim" is the least precise: it covers two districts.)
LEVEL_RANK = {
    "district":       0,
    "sub_district":   1,
    "town":           2,
    "block":          3,
    "gram_panchayat": 4,
    "ward":           5,
    "village":        6,
    "old_district":   7,
}
NO_RANK = 99                       # "not seen yet": worse than every real rank

# Kinds of name that can tell the sub-district.
# A block or a gram panchayat can spread over several sub-districts, so they are not used.
SUB_DISTRICT_LEVELS = {"sub_district", "town", "ward", "village"}
