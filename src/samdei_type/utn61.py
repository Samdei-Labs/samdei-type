"""Khmer output in the encoding structure of Unicode Technical Note #61.

UTN #61 "Khmer Encoding Structure" (https://www.unicode.org/notes/tn61/) defines one encoding per visual form. Every
Khmer string the converter returns follows it:

- normalize(text): SIL khnormal without its coeng DA -> coeng TA rewrite. Characters are put in canonical order; the
  visual form does not change. Coeng TA (U+17D2 U+178F) and coeng DA (U+17D2 U+178A) are both kept as written and never
  converted into each other.
- is_valid(text): normalize leaves the text unchanged, it parses as UTN #61 Modern Khmer syllables ("Conclusion / Modern
  Khmer"), and it has no deprecated (U+17A3 U+17A4) or discouraged (U+17B4 U+17B5 U+17D3 U+17D8) character.
  Latin letters, digits, spaces, punctuation and emoji always pass.
- clean_nbest(hyps): the post-step on one n-best list: every candidate normalized, candidates that become identical
  merged, candidates that are still not valid dropped.
- violations(text): (code point index, reason code) for every place the text leaves the structure.

How the text is drawn is the font's job: nothing here changes a visual form to work around a font.
"""
from __future__ import annotations

import re

from .khnormal import Cats, charcat, khres, lunar

__all__ = ["normalize", "is_valid", "violations", "clean_nbest", "CODES"]


def normalize(txt: str) -> str:
    """SIL khnormal (vendored in khnormal.py, MIT) without its coeng DA -> coeng TA substitution: the same steps, in
    the same order, with that one line left out."""
    charcats = [charcat(c) for c in txt]
    for i in range(1, len(charcats)):
        if txt[i - 1] in "\u200D\u17D2" and charcats[i] in (Cats.Base, Cats.Coeng):
            charcats[i] = charcats[i - 1]
    i = 0
    res = []
    while i < len(charcats):
        c = charcats[i]
        if c != Cats.Base:
            res.append(txt[i])
            i += 1
            continue
        j = i + 1
        while j < len(charcats) and charcats[j].value > Cats.Base.value:
            j += 1
        newindices = sorted(range(i, j), key=lambda e: (charcats[e].value, e))
        replaces = "".join(txt[n] for n in newindices)
        replaces = re.sub("(\u200D?\u17D2)[\u17D2\u200C\u200D]+", r"\1", replaces)
        replaces = re.sub("\u17BE\u17B6", "\u17C4\u17B8", replaces)
        replaces = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B8", "\u17BE\\1", replaces)
        replaces = re.sub("\u17C1([\u17BB-\u17BD]?)\u17B6", "\u17C4\\1", replaces)
        replaces = re.sub("(\u17BE)(\u17BB)", r"\2\1", replaces)
        replaces = re.sub(("((?:{STRONG})[\u17C1-\u17C5]?)\u17BB" + "(?={VA}|\u17D0)").format(**khres), "\\1\u17CA",
                          replaces, flags=re.X)
        replaces = re.sub(("((?:{NSTRONG})[\u17C1-\u17C5]?)\u17BB" + "(?={VA}|\u17D0)").format(**khres), "\\1\u17C9",
                          replaces, flags=re.X)
        replaces = re.sub("(\u17D2\u179A)(\u17D2[\u1780-\u17B3])", r"\2\1", replaces)
        # (khnormal's coeng DA -> coeng TA substitution is left out here)
        replaces = re.sub("(\u17E1?)([\u17E0-\u17E9])\u17D2\u17D4", lambda m: lunar(m, 0x19E0), replaces)
        replaces = re.sub("\u17D4\u17D2(\u17E1?)([\u17E0-\u17E9])", lambda m: lunar(m, 0x19F0), replaces)
        replaces = re.sub("\u17D4\u17D2\u17D4", "\u19F0", replaces)
        res.append(replaces)
        i = j
    return "".join(res)


# UTN #61 Modern Khmer syllable structure:
#   Syllable = Base Robat? Coengs? Shifter? Vowel? Modifiers? Final? | Other

def _rng(a: int, b: int) -> set[int]:
    return set(range(a, b + 1))


BASE = _rng(0x1780, 0x17A2) | _rng(0x17A5, 0x17B3)
RO, BA, ROBAT, COENG = 0x179A, 0x1794, 0x17CC, 0x17D2
ZWSP, ZWNJ, ZWJ = 0x200B, 0x200C, 0x200D
SHIFTERS = {0x17C9, 0x17CA}
VOWELS = _rng(0x17B6, 0x17C5)
MOD1 = {0x17C6, 0x17CB, 0x17CD, 0x17CE, 0x17CF, 0x17D1}          # + [17D0 17DD] when not after U+17BB
MOD_U = {0x17D0, 0x17DD}
MOD2 = {0x17C6, 0x17CB} | _rng(0x17CD, 0x17D1) | {0x17DD}
FINALS = {0x17C7, 0x17C8}
DEPRECATED = {0x17A3, 0x17A4}                                     # UTN #61 "Deprecated or discouraged"
DISCOURAGED = {0x17B4, 0x17B5, 0x17D3, 0x17D8}
UNASSIGNED = {0x17DE, 0x17DF} | _rng(0x17EA, 0x17EF) | _rng(0x17FA, 0x17FF)   # Khmer blocks, Unicode 15.1
STRONG_BASE = (_rng(0x1780, 0x1783) | _rng(0x1785, 0x1788) | _rng(0x178A, 0x178D) | _rng(0x178F, 0x1792)
               | _rng(0x1795, 0x1797) | _rng(0x179E, 0x17A0) | {0x17A2})
ABOVE = _rng(0x17B7, 0x17BA) | {0x17BE, 0x17DD}                   # AboveVowel, plus 17B6 17C6
MARKS = _rng(0x17B6, 0x17D2) | {0x17DD}                            # combining Khmer characters

CODES = {
    "no_base": "a combining mark with no syllable to attach to (start of text, after a space, digit or Latin)",
    "zw_in_syllable": "ZWSP (a word separator) inside a syllable, before one of its marks",
    "stray_zwnj": "ZWNJ anywhere but right after a consonant shifter (UTN #61 allows it only there)",
    "zwj": "ZWJ next to a Khmer character (never used in Modern Khmer)",
    "unassigned": "an unassigned code point in the Khmer blocks",
    "stray_coeng": "U+17D2 not followed by a consonant or independent vowel",
    "three_coengs": "more than two coengs",
    "coeng_ro_first": "coeng RO before another coeng (UTN #61: coeng RO is stored second)",
    "coeng_after_vowel": "a coeng after the shifter, vowel or a sign (a final coeng; not Modern Khmer)",
    "two_shifters": "two consonant shifters",
    "shifter_order": "a consonant shifter after the vowel or a sign (it is stored right after the coengs)",
    "robat_order": "robat not right after the base",
    "u_above": "U+17BB + an above vowel: the visual form of a lowered shifter, encoded as two vowels",
    "two_vowels": "two dependent vowels (including the 'do not use' pairs such as U+17C1 U+17B8)",
    "vowel_order": "a vowel after a sign or final",
    "u_samyok": "U+17D0 or U+17DD after U+17BB",
    "three_modifiers": "more than two signs",
    "modifier_order": "a sign after the final (U+17C7/U+17C8) or in another impossible slot",
    "final_order": "a second final (U+17C7/U+17C8)",
    "zwnj_shifter": "ZWNJ after a shifter where it cannot stop a lowering (UTN #61 allows it only there)",
}


def _is_khmer(c: int | None) -> bool:
    return c is not None and (0x1780 <= c <= 0x17FF or 0x19E0 <= c <= 0x19FF)


def _strong(base: int, coengs: list[int]) -> bool:
    """The note's StrongContext as its prose says: no BA in the cluster and at least one strong consonant
    (independent vowels count as weak consonants)."""
    cons = [base, *coengs]
    return BA not in cons and any(c in STRONG_BASE for c in cons)


def _above(s: list[int], k: int, samyok: bool) -> bool:
    c = s[k] if k < len(s) else None
    if c in ABOVE or (c == 0x17B6 and k + 1 < len(s) and s[k + 1] == 0x17C6):
        return True
    if samyok:
        if c in (0x17C1, 0x17C2, 0x17C3):
            k += 1
            c = s[k] if k < len(s) else None
        return c == 0x17D0
    return False


def violations(text: str) -> list[tuple[int, str]]:
    """[(code point index, reason code)] for every place the text leaves the UTN #61 Modern Khmer structure (one
    finding per error; the codes are in CODES)."""
    s = [ord(c) for c in text]
    n = len(s)
    out: list[tuple[int, str]] = []
    syl = None          # state of the syllable that ended at index syl["end"]
    stray_end = -1      # end of the current run of stray marks
    i = 0
    while i < n:
        c = s[i]
        if c in BASE:
            j = i + 1
            st = {"robat": False, "coengs": [], "shifter": False, "vowel": None, "mods": 0, "final": False}
            if j < n and s[j] == ROBAT:
                st["robat"] = True
                j += 1
            while len(st["coengs"]) < 2 and j + 1 < n and s[j] == COENG and s[j + 1] in BASE:
                if st["coengs"] and st["coengs"][0] == RO:
                    break       # Coengs = ((17D2 NonRo)? 17D2 Base): coeng RO only second
                st["coengs"].append(s[j + 1])
                j += 2
            if j < n and s[j] in SHIFTERS:
                st["shifter"] = True
                sh = s[j]
                j += 1
                if j < n and s[j] == ZWNJ:
                    strong = _strong(c, st["coengs"])
                    ok = (_above(s, j + 1, False) and strong) if sh == 0x17CA else \
                         (_above(s, j + 1, True) and not strong)
                    if not ok:
                        out.append((j, "zwnj_shifter"))
                    j += 1      # parse on as if the ZWNJ were not there
            if j < n and s[j] in VOWELS:
                st["vowel"] = s[j]
                j += 1
            if j < n and (s[j] in MOD1 or (s[j] in MOD_U and s[j - 1] != 0x17BB)):
                st["mods"] = 1
                j += 1
                if j < n and s[j] in MOD2:
                    st["mods"] = 2
                    j += 1
            if j < n and s[j] in FINALS:
                st["final"] = True
                j += 1
            st["end"] = j
            syl = st
            i = j
            continue
        if c in MARKS:
            if not (i > 0 and stray_end == i):
                out.append((i, _classify(s, i, syl)))   # one finding per run of stray marks
            stray_end = i + 1
            i += 1
            continue
        if c == ZWNJ or (c == ZWJ and (_is_khmer(s[i - 1] if i else None)
                                       or _is_khmer(s[i + 1] if i + 1 < n else None))):
            out.append((i, "stray_zwnj" if c == ZWNJ else "zwj"))
            stray_end = i + 1           # marks right after it belong to the same finding
            i += 1
            continue
        if c in UNASSIGNED:
            out.append((i, "unassigned"))
        i += 1      # Other (U+17D3-17DC, deprecated letters), digits, Latin, spaces, ZWSP, emoji ZWJ, lunar symbols
    return out


def _classify(s: list[int], i: int, syl: dict | None) -> str:
    c = s[i]
    attached = syl is not None and syl["end"] == i
    if not attached:
        if i > 0 and s[i - 1] == ZWSP and syl is not None and syl["end"] == i - 1:
            return "zw_in_syllable"
        return "no_base"
    if c == COENG:
        if i + 1 >= len(s) or s[i + 1] not in BASE:
            return "stray_coeng"
        if len(syl["coengs"]) == 2:
            return "three_coengs" if not (syl["shifter"] or syl["vowel"] or syl["mods"] or syl["final"]) \
                else "coeng_after_vowel"
        if syl["coengs"] == [RO] and not (syl["shifter"] or syl["vowel"] or syl["mods"] or syl["final"]):
            return "coeng_ro_first"
        if syl["shifter"] and not (syl["vowel"] or syl["mods"] or syl["final"]):
            return "shifter_order"      # the shifter is stored after the coengs
        return "coeng_after_vowel"
    if c in SHIFTERS:
        return "two_shifters" if syl["shifter"] and not (syl["vowel"] or syl["mods"] or syl["final"]) \
            else "shifter_order"
    if c == ROBAT:
        return "robat_order"
    if c in VOWELS:
        if syl["vowel"] == 0x17BB and c in ABOVE:
            return "u_above"
        if syl["vowel"] is not None and not (syl["mods"] or syl["final"]):
            return "two_vowels"
        return "vowel_order"
    if c in MOD_U and s[i - 1] == 0x17BB:
        return "u_samyok"
    if c in MOD2 or c in MOD_U:
        if syl["final"]:
            return "modifier_order"
        return "three_modifiers" if syl["mods"] == 2 else "modifier_order"
    if c in FINALS:
        return "final_order"
    return "modifier_order"


def is_valid(text: str) -> bool:
    """True when text follows UTN #61: normalize leaves it unchanged, it parses as Modern Khmer syllables, and it has
    no deprecated or discouraged character. Text without Khmer always passes."""
    if any(ord(ch) in DEPRECATED or ord(ch) in DISCOURAGED for ch in text):
        return False
    return normalize(text) == text and not violations(text)


def clean_nbest(hyps: list[tuple[str, float]], fallback: str | None = None) -> list[tuple[str, float]]:
    """The UTN #61 post-step on one n-best list [(text, score)], best first, as the converter returns it: each text is
    normalized, a text that becomes identical to an earlier one is merged into it (the earlier, better score is kept),
    and a text that is still not valid is dropped. The order is kept. If no candidate is valid, the list is
    [(fallback, -inf)] when fallback is given and valid (the converter passes the romanized piece, so the user's own
    text comes back instead of nothing), else empty. Every text returned passes is_valid."""
    seen: set[str] = set()
    good: list[tuple[str, float]] = []
    for text, score in hyps:
        t = normalize(text)
        if t in seen:
            continue
        seen.add(t)
        if is_valid(t):
            good.append((t, score))
    if not good and fallback is not None and is_valid(fallback):
        return [(fallback, float("-inf"))]
    return good
