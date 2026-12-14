"""
The voting: pick one code (district or sub-district) from pieces of evidence.

    evidence = [("name:jorethang",    {Namchi}),
                ("name:south sikkim", {Namchi}),
                ("pincode:737121",    {Gangtok, Mangan, Namchi, Soreng})]

Every piece of evidence gives one vote to every code it points to.
    Namchi 3, Gangtok 1, Mangan 1, Soreng 1  ->  Namchi
"""
from collections import defaultdict


def decide(evidence, rank_of):
    """Return (chosen code or None, confidence or None, details).

    evidence : list of (label, set of codes)
    rank_of  : function code -> rank (lower = more precise name); breaks a tie

    Rules
      * most votes wins
      * a tie is broken by the most precise kind of name (rank_of)
      * still a tie, or only ONE piece of evidence that is itself ambiguous
        -> nothing is chosen (we do not guess); the candidates are returned
    Confidence
      high   : 2+ pieces agree, none disagrees, no tie had to be broken
      medium : only 1 piece, or more agree than disagree, or a tie was broken
      low    : as many (or more) disagree as agree
    details : {"agree": [...], "disagree": [...], "candidates": [...]}
    """
    # 1. count the votes
    votes = defaultdict(int)
    for label, codes in evidence:
        for code in codes:
            votes[code] += 1
    if not votes:
        return None, None, {"candidates": []}

    # 2. the codes with the most votes
    top = max(votes.values())
    winners = [code for code, v in votes.items() if v == top]

    # 3. a tie: keep only the code(s) named by the most precise kind of name
    tie_broken = False
    if len(winners) > 1:
        rank = {code: rank_of(code) for code in winners}
        best = min(rank.values())
        most_precise = [code for code in winners if rank[code] == best]
        if len(most_precise) != 1 or len(evidence) < 2:
            return None, None, {"candidates": sorted(winners, key=str)}
        winners, tie_broken = most_precise, True

    # 4. which evidence agrees with the winner, which does not
    chosen = winners[0]
    agree = [label for label, codes in evidence if chosen in codes]
    disagree = [label for label, codes in evidence if chosen not in codes]

    # 5. confidence
    if not disagree and len(agree) >= 2 and not tie_broken:
        confidence = "high"
    elif not disagree or len(agree) > len(disagree):
        confidence = "medium"
    else:
        confidence = "low"

    return chosen, confidence, {
        "agree": agree,
        "disagree": disagree,
        "candidates": sorted(votes, key=lambda code: -votes[code]),   # most votes first
    }
