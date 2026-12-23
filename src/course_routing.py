"""Automatic 3-tier course routing and fast hybrid dense+lexical reranking."""

import math
import re
from collections import Counter

from guardrails import clean_pdf_glyphs
from observability import record_span_metric, traced

_COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,4}\d{4}[A-Z]?)\b")
_COURSE_ANNOTATION_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalize_course_code(raw: str | None) -> str:
    """Normalize course labels like 'CS2100 (LabTA)' or 'MA2104 (Tentative)' -> 'CS2100' / 'MA2104'."""
    text = (raw or "").strip()
    if not text:
        return ""
    cleaned = _COURSE_ANNOTATION_RE.sub("", text).strip()
    return (cleaned or text).upper()
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in is it its of on or the their that this to what "
    "when where which with you your explain give according compare differ between question using use must "
    "hold standard form defined definition mean means about over kind unit make makes start".split()
)


def query_terms(text):
    """Extract normalized alphanumeric content terms and notable math/technical tokens."""
    cleaned = clean_pdf_glyphs(text or "")
    words = re.findall(r"[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_, ]+\))?|\d+(?:\.\d+)?", cleaned.casefold())
    terms = set()
    for w in words:
        base = w.split("(")[0].strip("'")
        if len(base) >= 3 and base not in _STOPWORDS:
            terms.add(base)
        elif w.replace(".", "", 1).isdigit() and len(w) >= 2:
            terms.add(w)
        if "(" in w and len(w) <= 16:
            terms.add(w.replace(" ", ""))
    return terms


@traced("extract_course_from_question")
def extract_course_from_question(question):
    """Tier 1: Detect an explicit course code (e.g., CS2040C, MA3220) written in the question."""
    matches = _COURSE_CODE_RE.findall(question or "")
    if len(set(matches)) == 1:
        record_span_metric("extracted", True)
        return matches[0]
    record_span_metric("extracted", False)
    return None


@traced("hybrid_rerank")
def hybrid_rerank_points(question, points, low_info_fn=None):
    """Phase 3: Re-score Qdrant candidates by combining cosine similarity with IDF-weighted lexical overlap."""
    if not points:
        return []
    q_terms = query_terms(question)
    if not q_terms:
        return list(points)

    cleaned_texts = [clean_pdf_glyphs((pt.payload or {}).get("text", "")) for pt in points]
    doc_term_sets = [query_terms(txt) for txt in cleaned_texts]

    # Compute IDF across the candidate pool so rare domain terms (e.g. "200", "bleu", "tcp", "valid") carry higher weight.
    n_docs = len(points)
    df = Counter()
    for tset in doc_term_sets:
        for t in q_terms & tset:
            df[t] += 1
    idf = {t: math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0 for t in q_terms}
    max_idf_sum = sum(idf.values()) or 1.0

    # Exact short-phrase bonus for verbatim examples or technical bigrams
    q_words = [w for w in re.findall(r"[a-z0-9]+", question.casefold()) if w not in _STOPWORDS and len(w) >= 2]
    bigrams = {f"{q_words[i]} {q_words[i+1]}" for i in range(len(q_words) - 1)} if len(q_words) >= 2 else set()

    scored = []
    for idx, (pt, txt, tset) in enumerate(zip(points, cleaned_texts, doc_term_sets)):
        dense = float(getattr(pt, "score", 0.0) or 0.0)
        matched_idf = sum(idf[t] for t in (q_terms & tset))
        lexical = matched_idf / max_idf_sum
        phrase_bonus = 0.0
        if bigrams:
            low_txt = " ".join(txt.casefold().split())
            hits = sum(1 for bg in bigrams if bg in low_txt)
            phrase_bonus = min(0.06, 0.02 * hits)
        is_low = bool(low_info_fn and low_info_fn(txt))
        combined = (0.90 * dense) + (0.10 * lexical) + phrase_bonus - (0.15 if is_low else 0.0)
        scored.append((is_low, -combined, -dense, idx, combined, pt))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    record_span_metric("candidates", len(scored))
    return [item[5] for item in scored]


@traced("course_routing")
def infer_course_route(points, low_info_fn=None, top_n=10):
    """Tier 2 & 3: Vote over top candidates to route confidently to one course or keep multi-course diversity."""
    informative = []
    for pt in points:
        payload = pt.payload or {}
        course = normalize_course_code(payload.get("course"))
        if not course:
            continue
        if low_info_fn and low_info_fn(payload.get("text", "")):
            continue
        informative.append((course, float(getattr(pt, "score", 0.0) or 0.0)))
        if len(informative) >= top_n:
            break

    if not informative:
        return {"route_mode": "unfiltered", "routed_course": None, "top_courses": [], "confidence": 0.0}

    weights = Counter()
    counts = Counter()
    for rank, (course, score) in enumerate(informative):
        weights[course] += (max(score, 0.0) ** 2) / (1.0 + 0.15 * rank)
        counts[course] += 1

    total_weight = sum(weights.values()) or 1.0
    ranked = [(c, round(w / total_weight, 4), counts[c]) for c, w in weights.most_common(3)]
    top_course, top_share, top_count = ranked[0]
    second_share = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = round(top_share - second_share, 4)

    # Tier 2: Confident single-course route when one course clearly dominates top-10 candidates.
    if top_count >= 3 and top_share >= 0.55 and margin >= 0.18:
        record_span_metric("routed", True)
        record_span_metric("confidence", top_share)
        return {
            "route_mode": "auto_routed",
            "routed_course": top_course,
            "top_courses": [{"course": c, "share": s, "hits": n} for c, s, n in ranked],
            "confidence": top_share,
            "margin": margin,
        }

    # Tier 3: Ambiguous / multi-course concept — keep cross-course results without guessing blindly.
    record_span_metric("routed", False)
    record_span_metric("confidence", top_share)
    return {
        "route_mode": "multi_course",
        "routed_course": None,
        "top_courses": [{"course": c, "share": s, "hits": n} for c, s, n in ranked],
        "confidence": top_share,
        "margin": margin,
    }
