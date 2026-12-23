"""Narration checks against the measured script bands of the reference Shorts."""

import re
import statistics

# Medians and ranges measured from 10 reference Shorts (68-81 s each).
WPM = (135, 177, 199)              # min, median, max words per minute
FIRST_SENTENCE_WORDS = (4, 6, 10)
SENTENCE_WORDS_MEDIAN = (11, 14, 19)
TOTAL_WORDS = (172, 211, 240)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def check(texts: list[str], duration: float | None = None) -> list[str]:
    """Return human-readable warnings for a narration (list of scene texts); empty means it fits the bands."""
    text = " ".join(t.strip() for t in texts)
    sents = sentences(text)
    if not sents:
        return ["The narration is empty."]
    warnings = []
    lo, _, hi = FIRST_SENTENCE_WORDS
    first = len(sents[0].split())
    if not lo <= first <= hi:
        warnings.append(f"First sentence has {first} words; the reference hooks use {lo}-{hi} "
                        "(a bold claim or a 'What if / Could you' question).")
    med = statistics.median(len(s.split()) for s in sents)
    lo, _, hi = SENTENCE_WORDS_MEDIAN
    if not lo <= med <= hi:
        warnings.append(f"Median sentence length is {med:g} words; the reference uses {lo}-{hi}.")
    words = len(text.split())
    if duration:
        wpm = words / duration * 60
        lo, _, hi = WPM
        if not lo <= wpm <= hi:
            warnings.append(f"Narration pace is {wpm:.0f} words/min; the reference Shorts run {lo}-{hi} (median {WPM[1]}).")
    return warnings
