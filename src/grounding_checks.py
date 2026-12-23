"""Conservative mechanical checks; not a semantic citation verifier."""

import re

from citation_utils import citation_numbers


def normalize(text):
    return " ".join(text.casefold().split())


def unsupported_quotes(question, sources, answer):
    available = {source.get("number", index): normalize(source.get("text", ""))
                 for index, source in enumerate(sources, 1)}
    missing = []
    for match in re.finditer(r'"([^"\n]{8,})"|“([^”\n]{8,})”', answer):
        context = answer[max(0, match.start() - 250):match.start()]
        attribution = re.search(r"\b(?:states?|says?|reads?|quotes?)\b[^.!?]{0,100}$", context, re.I)
        if not attribution:
            continue
        quote = match.group(1) or match.group(2)
        before = context[:attribution.start()]
        before = before[before.rfind("\n\n") + 2:]
        after = answer[match.end():match.end() + 80]
        following = re.match(r"\s*[.,;:]?\s*((?:\[\s*\d+(?:\s*,\s*\d+)*\s*\]\s*)+)", after)
        cited = citation_numbers(before) | citation_numbers(following.group(1) if following else "")
        if not cited or not any(number in available and normalize(quote) in available[number] for number in cited):
            missing.append(quote)
    return missing


def safe_answer(question, sources, answer):
    missing = unsupported_quotes(question, sources, answer)
    if not missing:
        return answer, []
    return ("I could not verify a quotation in the generated answer against the retrieved passages. "
            "Please inspect the sources or provide more information before relying on an answer."), missing


def missing_conjoined_conditions(question, sources, answer):
    """Flag omitted names in explicit indexed equality conditions joined by AND."""
    if not re.search(r"\b(?:conditions?|requirements?)\b", question, re.I) or len(sources) != 1:
        return []
    text = sources[0].get("text", "")
    pattern = r"\(\s*([A-Za-z]\w*)\s*\[[^\]]+\]\s*=\s*[^)]+\)\s*AND\s*\(\s*([A-Za-z]\w*)\s*\[[^\]]+\]\s*="
    pairs = re.findall(pattern, text, flags=re.I)
    missing = []
    for pair in pairs:
        for name in pair:
            if not re.search(r"\b" + re.escape(name) + r"\b", answer, re.I) and name.casefold() not in {x.casefold() for x in missing}:
                missing.append(name)
    return missing
