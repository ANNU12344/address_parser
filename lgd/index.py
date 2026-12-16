"""
The name index: every LGD name of Sikkim, and which district(s) it lies in.

    index["gangtok"]          -> [("district", "Gangtok", {Gangtok}, {}), ...]
    index["development area"] -> [("ward", "Development Area", {Gangtok}, {Gangtok SD})]
    index["east sikkim"]      -> [("old_district", "east sikkim", {Gangtok, Pakyong}, {})]

Each entry is (level, display name, district codes, sub-district codes).
One spelling can have several entries: "rangpo" is a town AND a sub-district.

villages["kitam"] -> [(village code, "Kitam", sub-district code)]   (to report the village)
village_gps / village_blocks / pin_villages / zila_panchayat: see _add_village_details()
"""
from collections import defaultdict

from .settings import ALIASES, OLD_DISTRICT_NAMES
from .text import name_variants, norm


class LgdData:
    """All LGD names of Sikkim, indexed by spelling, plus pin code -> districts."""

    def __init__(self, rows):
        """rows: the result of db.load_rows()."""
        # code -> name
        self.district_name = {code: name for code, name in rows["district"]}
        # sub-district code -> (name, district code)
        self.sub_district = {code: (name, dist) for code, dist, name in rows["sub_district"]}

        # helper maps used below
        self._sd_district = {sd: dist for sd, (name, dist) in self.sub_district.items()}
        self._village_sd = {code: sd for code, sd, name, pin in rows["village"]}

        # spelling -> list of (level, display name, district codes, sub-district codes)
        self.index = defaultdict(list)

        self._add_districts()
        self._add_sub_districts()
        self._add_old_district_names()
        self._add_blocks(rows)
        self._add_villages(rows)
        local_bodies = {code: (name, cat, typ) for code, cat, typ, name in rows["local_body"]}
        self._add_gram_panchayats(rows, local_bodies)
        self._add_towns_and_wards(rows, local_bodies)
        self._add_pin_codes(rows)
        self._add_village_details(rows, local_bodies)

        # longest name in words: find_names() never tries a longer phrase
        self.max_words = max(len(key.split()) for key in self.index)

    # -----------------------------------------------------------------------
    # Building the index
    # -----------------------------------------------------------------------
    def _add(self, level, name, districts, sub_districts=(), strip_prefix=False):
        """Put every spelling of `name` into the index.

        Districts outside Sikkim (or unknown, None) are dropped; a name that is
        left with no district is not added at all.
        """
        districts = frozenset(d for d in districts if d in self.district_name)
        if not districts:
            return
        for spelling in name_variants(name, strip_prefix):
            self.index[spelling].append((level, name, districts, frozenset(sub_districts)))

    def _districts_of(self, sub_districts):
        """Districts of a set of sub-district codes."""
        return {self._sd_district.get(sd) for sd in sub_districts}

    def _add_districts(self):
        # "Gangtok", "Gangtok District", "Gangtok Dist"
        for code, name in self.district_name.items():
            self._add("district", name, {code})
            for word in ("district", "dist"):
                self._add("district", f"{name} {word}", {code})

    def _add_sub_districts(self):
        for code, (name, dist) in self.sub_district.items():
            self._add("sub_district", name, {dist}, {code})

    def _add_old_district_names(self):
        # "East Sikkim", "East District", "East Dist" -> today's districts
        code_of = {norm(name): code for code, name in self.district_name.items()}
        for direction, new_names in OLD_DISTRICT_NAMES.items():
            codes = {code_of[norm(n)] for n in new_names if norm(n) in code_of}
            for suffix in ("sikkim", "district", "dist"):
                self._add("old_district", f"{direction} {suffix}", codes)

    def _add_blocks(self, rows):
        # a block's sub-districts = the sub-districts of its villages
        block_sds = defaultdict(set)
        for village, block in rows["village_block"]:
            if village in self._village_sd:
                block_sds[block].add(self._village_sd[village])
        for code, dist, name in rows["block"]:
            self._add("block", name, {dist}, block_sds[code])

    def _add_villages(self, rows):
        # spelling -> [(village code, LGD name, sub-district code)], to report the village itself
        self.villages = defaultdict(list)
        for code, sd, name, pin in rows["village"]:
            self._add("village", name, {self._sd_district.get(sd)}, {sd})
            if sd in self._sd_district:
                for spelling in name_variants(name):
                    self.villages[spelling].append((code, name, sd))

    def _add_gram_panchayats(self, rows, local_bodies):
        # a gram panchayat's district = the district of its villages
        gp_sds = defaultdict(set)
        for village, body in rows["village_local_body"]:
            if village in self._village_sd:
                gp_sds[body].add(self._village_sd[village])
        for code, (name, category, type_name) in local_bodies.items():
            if type_name == "Gram Panchayat":
                self._add("gram_panchayat", name, self._districts_of(gp_sds[code]), gp_sds[code])

    def _add_towns_and_wards(self, rows, local_bodies):
        # Towns (urban local bodies, category "ULB") and their wards.
        # A ward's district comes from lgd_ward_coverage; a town covers all its wards.
        # Rural ward names are NOT used: they are too common ("Daragaon", "Rai Gaon").
        ward_sds = defaultdict(set)
        for ward, sd in rows["ward_coverage"]:
            ward_sds[ward].add(sd)

        town_sds = defaultdict(set)
        for ward, body, name in rows["ward"]:
            if body in local_bodies and local_bodies[body][1] == "ULB":
                town_sds[body] |= ward_sds[ward]
                # strip_prefix: "Lower MG Marg" is also found as "MG Marg"
                self._add("ward", name, self._districts_of(ward_sds[ward]), ward_sds[ward],
                          strip_prefix=True)

        for code, (name, category, type_name) in local_bodies.items():
            if category == "ULB":
                self._add("town", name, self._districts_of(town_sds[code]), town_sds[code])

    def _add_pin_codes(self, rows):
        # pin code -> districts of the villages that have this pin code
        # pin code -> codes of the villages that have this pin code
        self.pin_districts = defaultdict(set)
        self.pin_villages = defaultdict(set)
        for code, sd, name, pin in rows["village"]:
            if pin and sd in self._sd_district:
                self.pin_districts[pin.strip()].add(self._sd_district[sd])
                self.pin_villages[pin.strip()].add(code)

    def _add_village_details(self, rows, local_bodies):
        """What LGD knows about each village, and the Zila Panchayat of each district.

            village_info[code]   -> (name, sub-district code)
            village_gps[code]    -> [(GP code, GP name)]      (lgd_village_local_body)
            village_blocks[code] -> [(block code, block name)] (lgd_village_block)
            zila_panchayat[district code] -> (ZP code, ZP name)
        """
        self.village_info = {code: (name, sd) for code, sd, name, pin in rows["village"]
                             if sd in self._sd_district}

        self.village_gps = defaultdict(list)
        for village, body in rows["village_local_body"]:
            if village in self.village_info and body in local_bodies \
                    and local_bodies[body][2] == "Gram Panchayat":
                self.village_gps[village].append((body, local_bodies[body][0]))

        block_name = {code: name for code, dist, name in rows["block"]}
        self.village_blocks = defaultdict(list)
        for village, block in rows["village_block"]:
            if village in self.village_info and block in block_name:
                self.village_blocks[village].append((block, block_name[block]))

        # Zila Panchayats are named after their district: "Pakyong District"
        code_of = {norm(name): code for code, name in self.district_name.items()}
        self.zila_panchayat = {}
        for code, (name, category, type_name) in local_bodies.items():
            if type_name == "Zila Panchayat":
                district = code_of.get(norm(name.replace("District", "")))
                if district is not None:
                    self.zila_panchayat[district] = (code, name)

    # -----------------------------------------------------------------------
    # Searching
    # -----------------------------------------------------------------------
    def find_names(self, text):
        """LGD names written in the text: {spelling: index entries}.

        Reads the words from left to right. At each word it first tries the
        longest phrase ("development area"), then shorter ones ("development").
        A matched phrase is skipped as a whole, so words are never used twice.
        The same name written twice is counted once.
        """
        words = [ALIASES.get(w, w) for w in norm(text).split()]   # "gtk" -> "gangtok"
        found, i = {}, 0
        while i < len(words):
            longest = min(self.max_words, len(words) - i)
            for n in range(longest, 0, -1):
                phrase = " ".join(words[i:i + n])
                if phrase in self.index:
                    found.setdefault(phrase, self.index[phrase])
                    i += n                          # jump over the matched words
                    break
            else:
                i += 1                              # no LGD name starts here
        return found
