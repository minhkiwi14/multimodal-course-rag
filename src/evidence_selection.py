"""Conservative lexical focus for clear single-passage questions."""

import re

from retrieval_strategy import low_information, subqueries
from observability import traced

STOPWORDS = frozenset("a an and are as at be by can do does for from how in is it its of on or the their that this to what when where which with you your explain give according compare differ between question using use must hold standard form".split())


def content_terms(text):
    words = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", text.casefold())
    return {word for word in words if word not in STOPWORDS and (len(word) >= 3 or word.isdigit())}


def needs_broad_context(question):
    """Keep broad evidence for explicit comparisons, multi-part questions, and multi-condition queries."""
    return (len(subqueries(question)) != 1 or
            bool(re.search(r"\b(?:compare|compared|comparing|comparison|differ|differs|differences|difference|respectively|versus|vs\.?|conditions?|requirements?)\b", question, re.I)))


@traced("limit_context_sources")
def limit_context_sources(question, sources, limit=5):
    """Bound simple-question context while retaining source objects and their citation numbers."""
    if len(sources) <= limit or needs_broad_context(question):
        return sources
    terms = content_terms(question)
    selected = list(sources[:min(3, limit)])
    covered = set().union(*(content_terms(item.get("text", "")) & terms for item in selected))
    remaining = list(sources[len(selected):])
    while remaining and len(selected) < limit:
        gains = [len((content_terms(item.get("text", "")) & terms) - covered)
                 if not low_information(item.get("text", "")) else 0 for item in remaining]
        best = max(range(len(remaining)),
                   key=lambda index: (gains[index], -index))
        item = remaining.pop(best)
        selected.append(item)
        covered |= content_terms(item.get("text", "")) & terms
    chosen = {id(item) for item in selected}
    return [item for item in sources if id(item) in chosen]


@traced("focus_sources")
def focus_sources(question, sources):
    """Focus only if one informative passage matches most meaningful query terms."""
    if needs_broad_context(question):
        return sources
    terms = content_terms(question)
    if len(terms) < 3:
        return sources
    ranked = []
    for source in sources:
        text = source.get("text", "")
        if low_information(text):
            continue
        hits = len(terms & content_terms(text))
        ranked.append((hits / len(terms), hits, source))
    if not ranked:
        return sources
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    score, hits, selected = ranked[0]
    next_score = ranked[1][0] if len(ranked) > 1 else 0.0
    if score < 0.75 or hits < 3 or score - next_score < 0.15:
        return sources
    return [selected]
