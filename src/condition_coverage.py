"""Recognize a narrow, explicitly conjoined indexed-condition pattern."""

import re


def conjoined_conditions_explicitly_answered(question, sources, answer):
    """Check a TRUE condition and a same-field equality in one source.

    This is deliberately narrow: it does not infer or validate arbitrary formulas.
    """
    if len(sources) != 1 or not re.search(r"\b(?:conditions?|requirements?)\b", question, re.I):
        return False
    pattern = (r"\(\s*(?P<flag>[A-Za-z]\w*)\s*\[[^\]]+\]\s*=\s*TRUE\s*\)\s*AND\s*"
               r"\(\s*(?P<field>[A-Za-z]\w*)\s*\[[^\]]+\]\s*=\s*(?P=field)\s*\[(?P<target>[^\]]+)\]\s*\)")
    match = re.search(pattern, sources[0].get("text", ""), re.I)
    if not match:
        return False
    # Negated wording is never treated as an affirmative statement of the conditions.
    if re.search(r"\b(?:not|never|false|invalid|mismatch|doesn.t|don.t)\b", answer, re.I):
        return False
    flag, field = (re.escape(match.group(name)) for name in ("flag", "field"))
    target_terms = re.findall(r"[A-Za-z]\w*", match.group("target"))
    if not target_terms or not re.search(r"\b" + re.escape(target_terms[-1]) + r"\b", answer, re.I):
        return False
    flag_asserted = re.search(r"\b" + flag + r"\b[^.!?]{0,70}\btrue\b|\btrue\b[^.!?]{0,70}\b" + flag + r"\b", answer, re.I)
    field_asserted = re.search(r"\b" + field + r"\b[^.!?]{0,100}\b(?:match(?:es|ing)?|equal(?:s|led)?|same)\b|\b(?:match(?:es|ing)?|equal(?:s|led)?|same)\b[^.!?]{0,100}\b" + field + r"\b", answer, re.I)
    return bool(flag_asserted and field_asserted)
