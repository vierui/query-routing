"""
String matching utilities for KILT evaluation.
"""

import re
import string
from collections import Counter
from rouge_score import rouge_scorer


def normalize_answer(text: str) -> str:
    """
    Normalize answer for exact match comparison.

    Follows SQuAD/KILT normalization:
    - Lowercase
    - Remove punctuation
    - Remove articles (a, an, the)
    - Normalize whitespace

    Args:
        text: Answer string

    Returns:
        Normalized string
    """
    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove articles
    text = re.sub(r'\b(a|an|the)\b', ' ', text)

    # Normalize whitespace
    text = ' '.join(text.split())

    return text.strip()


def compute_exact_match(predicted: str, expected: str) -> float:
    """
    Compute exact match (0 or 1) after normalization.

    Args:
        predicted: Predicted answer
        expected: Gold answer

    Returns:
        1.0 if exact match, 0.0 otherwise
    """
    pred_norm = normalize_answer(predicted)
    exp_norm = normalize_answer(expected)

    return 1.0 if pred_norm == exp_norm else 0.0


def compute_f1(predicted: str, expected: str) -> float:
    """
    Compute token-level F1 score.

    Uses word overlap between predicted and expected answers.

    Args:
        predicted: Predicted answer
        expected: Gold answer

    Returns:
        F1 score (0.0-1.0)
    """
    pred_tokens = normalize_answer(predicted).split()
    exp_tokens = normalize_answer(expected).split()

    if not pred_tokens or not exp_tokens:
        return 0.0

    # Count common tokens
    common = Counter(pred_tokens) & Counter(exp_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(exp_tokens)

    f1 = 2 * precision * recall / (precision + recall)

    return f1


def compute_rouge_l(predicted: str, expected: str) -> float:
    """
    Compute ROUGE-L (longest common subsequence F1).

    Uses Google's rouge-score library.

    Args:
        predicted: Predicted answer
        expected: Gold answer

    Returns:
        ROUGE-L F1 score (0.0-1.0)
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(expected, predicted)
    return scores['rougeL'].fmeasure