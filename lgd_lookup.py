"""
LGD lookup: fills the correct district / sub-district / state of a parsed address
from the LGD tables of the database (READ ONLY, nothing is written).

The code lives in the lgd/ package (see lgd/__init__.py for what each file does).
This file keeps the old import working and is the command-line test tool:
    import lgd_lookup
    lgd = lgd_lookup.lookup(address, pincode)
    lgd_lookup.apply_to_parsed(parsed, lgd, flags)

Why: the LLM only copies what is written. An address like
    "Flat 3B, Tashi Residency, 2nd Floor, Development Area, Gangtok, Sikkim - 737101"
has no "District" word, so the LLM cannot give a district (or gives "Sikkim").
Here plain code decides it from LGD data, with evidence.

How the district is decided
  1. Every LGD name written in the address is found (longest match first):
     district, sub-district, block, village, gram panchayat, town, urban ward,
     plus the old names "East/West/North/South Sikkim / District".
     Each name points to the district(s) it lies in.
         "Gangtok"           -> Gangtok
         "Development Area"  -> ward of Gangtok M Corp -> Gangtok
         "Singtam"           -> Gangtok (Singtam NP), Namchi, Pakyong (villages)
         "East Sikkim"       -> Gangtok or Pakyong   (East was split in 2021)
  2. The pin code points to the district(s) of the villages with that pin code.
  3. Each piece of evidence gives one vote to every district it points to.
     Most votes wins. A tie is broken by the most precise kind of name
     (district > sub-district > town > block > GP > ward > village > old name);
     still a tie -> NO district, the candidates are reported.
  4. Confidence
         high   : 2+ pieces of evidence agree, none disagrees
         medium : 1 piece of evidence, or more agree than disagree, or tie broken by level
         low    : as many disagree as agree  -> district is NOT filled in, only reported
  The sub-district is decided the same way, but only from names (never from the
  pin code: one pin code covers many sub-districts) and only inside the chosen district.

Database settings come from the .env file (see db_config.py and .env.example).

Test without the LLM:
    python lgd_lookup.py "Flat 3B, Development Area, Gangtok, Sikkim - 737101"
    python lgd_lookup.py --file sikkim_addresses.txt
"""
import argparse
import sys

from lgd import apply_to_parsed, get_data, lookup

__all__ = ["lookup", "apply_to_parsed", "get_data"]     # what `import lgd_lookup` offers


def print_result(address, result):
    """One address and its district / sub-district / notes, in a few lines."""
    d, s = result["district"], result["sub_district"]
    print(address)
    print(f"   district    : {d['name'] + ' [' + d['confidence'] + ']' if d else '-'}"
          f"   evidence: {', '.join(d['evidence']) if d else ''}")
    print(f"   sub_district: {s['name'] + ' [' + s['confidence'] + ']' if s else '-'}")
    for note in result["notes"]:
        print(f"   note: {note}")


def main():
    ap = argparse.ArgumentParser(description="LGD district lookup (no LLM)")
    ap.add_argument("address", nargs="?", help="one address")
    ap.add_argument("--file", help="text file, one address per line")
    args = ap.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            addresses = [line.strip() for line in f if line.strip()]
    elif args.address:
        addresses = [args.address]
    else:
        ap.error("give an address or --file")

    for address in addresses:
        result = lookup(address)
        if "error" in result:                 # database not reachable / .env incomplete
            print(result["error"])
            sys.exit(1)
        print_result(address, result)


if __name__ == "__main__":
    main()
