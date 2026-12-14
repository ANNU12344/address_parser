"""
LGD lookup package: finds the correct district / sub-district / state of a
Sikkim address from the LGD tables of the database (READ ONLY).

Files
  settings.py  fixed values: state, aliases, old district names, ranks   <- edit here
  text.py      norm() and name_variants(): make spellings comparable
  index.py     LgdData: every LGD name -> its district(s); find_names()
  db.py        reads the LGD tables once and keeps them in memory
  voting.py    decide(): most votes wins, with confidence
  resolver.py  lookup() and apply_to_parsed(): the steps put together

Use
  from lgd import lookup, apply_to_parsed
  result = lookup("Flat 3B, Development Area, Gangtok, Sikkim - 737101")
"""
from .db import get_data
from .resolver import apply_to_parsed, lookup

__all__ = ["lookup", "apply_to_parsed", "get_data"]
