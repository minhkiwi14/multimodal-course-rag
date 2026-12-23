"""Experimental focused citation retry for a single claim and passage."""
import copy
import re

from citation_verifier import evidence_match, fallback_evidence_window, review_issues
from claim_verifier_consensus import verify_second_prompt
from evidence_selection import content_terms
from retrieval_strategy import low_information


def focused_retry(answer, source, full_nli, original_gate, nli_check, model, use_gpu=False, progress=None):
    """Try a contiguous source window when full-passage entailment was withheld."""
    result = copy.deepcopy(original_gate)
    if full_nli.get('nli_label') != 'entailment' or original_gate.get('verdict') != 'unclear':
        return result
    lines = [line.strip() for line in source['text'].splitlines() if line.strip()]
    window = fallback_evidence_window(lines, answer)
    if not window or low_information(window):
        result['focused_reason'] = 'No informative lexical evidence window found'
        return result
    match, _ = evidence_match(window, source['number'], [source['number']], {source['number']: source})
    result['focused_window'] = window
    result['focused_window_match'] = match
    if match not in {'exact', 'whitespace_normalized'}:
        result['focused_reason'] = 'Evidence window is not contiguous within the cited source'
        return result
    if progress:
        progress.update('Checking focused evidence with the larger NLI model')
    window_nli = nli_check(window, answer)
    result['focused_nli'] = window_nli
    if window_nli.get('nli_label') != 'entailment':
        result['focused_reason'] = 'Focused evidence did not entail the claim'
        return result
    if progress:
        progress.update('Reviewing the focused cited passage with the local model')
    focused_source = {**source, 'text': window}
    review = verify_second_prompt(answer, [focused_source], model, use_gpu=use_gpu)
    issues = review_issues(answer, review)
    claims = review.get('claims', [])
    result['focused_review'] = review
    result['focused_review_issues'] = issues
    if len(claims) != 1 or claims[0].get('verdict') != 'supported' or issues:
        result['focused_reason'] = 'Focused citation review did not confirm the claim'
        return result
    quote = claims[0].get('evidence_quote', '')
    if not re.search(r'[=≤≥<>≡∧∨¬~]', quote) and len(re.findall(r'\b[A-Za-z]{3,}\b', quote)) < 4:
        result['focused_reason'] = 'Reviewer selected an evidence line too short to establish support'
        return result
    clean_claim = re.sub(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', '', answer)
    overlap = content_terms(clean_claim) & content_terms(quote)
    result['focused_line_term_overlap'] = sorted(overlap)
    if len(overlap) < 2:
        result['focused_reason'] = 'Selected citation line has insufficient content overlap with the claim'
        return result
    line_nli = nli_check(quote, answer)
    result['focused_line_nli'] = line_nli
    if line_nli.get('nli_label') != 'entailment':
        result['focused_reason'] = 'The selected citation line did not entail the claim'
        return result
    result.update(verdict='supported', operational_accept=True,
                  reason='Full and focused NLI plus focused citation review agree',
                  focused_reason='Contiguous cited window passed both focused checks',
                  supporting_source_number=source['number'], supporting_evidence=window)
    return result
