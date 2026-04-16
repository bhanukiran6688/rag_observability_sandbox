

import re

from app.schemas.metrics import AnswerQualityMetrics


_WORD_PATTERN = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in _WORD_PATTERN.findall(text)}


def _safe_overlap_ratio(numerator_terms: set[str], denominator_terms: set[str]) -> float:
    if not denominator_terms:
        return 0.0
    return len(numerator_terms.intersection(denominator_terms)) / len(denominator_terms)


class AnswerMetricsEvaluator:
    @staticmethod
    def evaluate(answer: str, expected_answer: str, context_text: str) -> AnswerQualityMetrics:
        answer_terms = _tokenize(answer)
        expected_terms = _tokenize(expected_answer)
        context_terms = _tokenize(context_text)

        answer_relevance = _safe_overlap_ratio(answer_terms, expected_terms)
        completeness = _safe_overlap_ratio(expected_terms, answer_terms)
        faithfulness = _safe_overlap_ratio(answer_terms, context_terms)

        return AnswerQualityMetrics(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(answer_relevance, 4),
            completeness=round(completeness, 4)
        )
    