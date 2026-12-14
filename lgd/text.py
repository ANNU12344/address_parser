"""
Text helpers: make names and addresses comparable.

Both the LGD names and the address go through norm(), so that
"M.G. Marg", "MG Marg" and "mg-marg" all become the same text "mg marg".
"""
import re

from .settings import IGNORE_NAMES, MIN_NAME_LEN, TOWN_SUFFIX


def norm(text):
    """Lower case, no dots or apostrophes, every other symbol becomes one space.

        "M.G Marg"         -> "mg marg"
        "Gangtok - 737101" -> "gangtok 737101"
    """
    text = str(text).lower().replace(".", "").replace("'", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def name_variants(name, strip_prefix=False):
    """All the ways an LGD name may be written in an address.

        "Rangpo (Np)"               -> {"rangpo"}
        "Deorali - Upper Syari"     -> {"deorali upper syari", "deorali", "upper syari"}
        "Gyalshing Nagar Panchayat" -> {"gyalshing nagar panchayat", "gyalshing"}
        "Lower MG Marg" (strip_prefix=True) -> {"lower mg marg", "mg marg"}

    Too short names and ordinary words (IGNORE_NAMES) are left out.
    """
    # 1. drop anything in brackets: "Rangpo (Np)" -> "Rangpo"
    base = re.sub(r"\(.*?\)", " ", name)
    variants = {norm(base)}

    # 2. a name like "Deorali - Upper Syari" is two places: add each part
    for part in re.split(r"\s+-\s+", base):
        variants.add(norm(part))

    for v in list(variants):
        # 3. without the town ending: "gyalshing nagar panchayat" -> "gyalshing"
        variants.add(TOWN_SUFFIX.sub("", v))
        # 4. (wards only) without upper / lower / middle: "lower mg marg" -> "mg marg"
        if strip_prefix:
            variants.add(re.sub(r"^(upper|lower|middle)\s+", "", v))

    return {v for v in variants if len(v) >= MIN_NAME_LEN and v not in IGNORE_NAMES}
