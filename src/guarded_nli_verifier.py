"""Experimental NLI-plus-citation gate for one claim and one source."""
import copy
import re

from citation_verifier import review_issues, verify_individual
from claim_verifier_consensus import verify_second_prompt


def combine_reviews(answer, nli_result, citation_review=None):
    """Never accept a claim solely on an NLI entailment prediction."""
    nli_label = nli_result['nli_label']
    if nli_label == 'contradiction':
        return {'verdict': 'unsupported', 'operational_accept': False,
                'reason': 'NLI predicts contradiction', 'nli': copy.deepcopy(nli_result), 'citation_review': None}
    if nli_label == 'neutral':
        return {'verdict': 'unclear', 'operational_accept': False,
                'reason': 'NLI predicts neutral: absence of entailment is not proof of contradiction',
                'nli': copy.deepcopy(nli_result), 'citation_review': None}
    if nli_label != 'entailment':
        raise ValueError('Unknown NLI label: ' + str(nli_label))
    if citation_review is None:
        raise ValueError('NLI entailment requires an independent citation review')
    claims = citation_review.get('claims', [])
    issues = review_issues(answer, citation_review)
    accepted = len(claims) == 1 and claims[0].get('verdict') == 'supported' and not issues
    return {'verdict': 'supported' if accepted else 'unclear', 'operational_accept': accepted,
            'reason': 'NLI and mechanically valid citation review agree' if accepted else 'Citation review did not confirm NLI support',
            'nli': copy.deepcopy(nli_result), 'citation_review': citation_review, 'citation_issues': issues}


def verify_guarded(answer, source, nli_result, model, use_gpu=False, progress=None):
    if nli_result['nli_label'] != 'entailment':
        return combine_reviews(answer, nli_result)
    if progress:
        progress.update('Checking NLI support against the cited passage')
    review = verify_individual(answer, [source], model, use_gpu=use_gpu, progress=progress)
    return combine_reviews(answer, nli_result, review)


def retry_guarded(answer, source, original, nli_check, model, use_gpu=False, progress=None):
    """Try an alternate citation review only after NLI entailment is withheld."""
    result = copy.deepcopy(original)
    if original['verdict'] != 'unclear' or original.get('nli', {}).get('nli_label') != 'entailment':
        return result
    if progress:
        progress.update('Retrying citation review and checking its quoted evidence')
    second = verify_second_prompt(answer, [source], model, use_gpu=use_gpu)
    result['retry_review'] = second
    issues = review_issues(answer, second)
    claims = second.get('claims', [])
    if len(claims) != 1 or claims[0].get('verdict') != 'supported' or issues:
        result['retry_reason'] = 'Retry did not produce a complete valid supported review'
        result['retry_issues'] = issues
        return result
    quote = claims[0].get('evidence_quote', '')
    if not re.search(r'[=≤≥<>≡∧∨¬~]', quote) and len(re.findall(r'\b[A-Za-z]{3,}\b', quote)) < 4:
        result['retry_reason'] = 'Selected quote is too short to establish support'
        return result
    quote_nli = nli_check(quote, answer)
    result['retry_quote_nli'] = quote_nli
    if quote_nli['nli_label'] != 'entailment':
        result['retry_reason'] = 'NLI did not find the selected quote sufficient'
        return result
    result['verdict'] = 'supported'
    result['operational_accept'] = True
    result['reason'] = 'NLI, alternate citation review, and NLI on its selected quote agree'
    result['retry_reason'] = 'Alternate supported review with valid quote passed quote-level NLI'
    return result
