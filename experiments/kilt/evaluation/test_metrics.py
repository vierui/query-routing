#!/usr/bin/env python3
"""
Test KILT metrics implementation
"""

from metrics import normalize_answer, compute_exact_match, compute_f1, compute_rouge_l


def test_normalize_answer():
    """Test answer normalization"""
    print("Testing normalize_answer()...")

    tests = [
        ("The quick brown fox", "quick brown fox"),
        ("A cat", "cat"),
        ("hello,  world!", "hello world"),
        ("  The   answer is 42  ", "answer is 42"),
    ]

    for input_text, expected in tests:
        result = normalize_answer(input_text)
        status = "✓" if result == expected else "✗"
        print(f"  {status} normalize_answer('{input_text}') = '{result}' (expected: '{expected}')")


def test_exact_match():
    """Test exact match computation"""
    print("\nTesting compute_exact_match()...")

    tests = [
        ("The answer is 42", "The answer is 42", 1.0),
        ("42", "42", 1.0),
        ("The answer is 42", "42", 0.0),
        ("on October 21, 2016", "on October 21 , 2016", 1.0),  # Punctuation normalized
        ("A cat", "cat", 1.0),  # Article removed
    ]

    for pred, expected, target_score in tests:
        score = compute_exact_match(pred, expected)
        status = "✓" if score == target_score else "✗"
        print(f"  {status} EM('{pred}', '{expected}') = {score:.2f} (expected: {target_score:.2f})")


def test_f1():
    """Test F1 score computation"""
    print("\nTesting compute_f1()...")

    tests = [
        ("The answer is 42", "The answer is 42", 1.0),
        ("The answer is 42", "answer is 42", 1.0),  # Subset match
        ("The quick brown fox", "brown fox", 0.67),  # Partial overlap
        ("completely different", "answer text", 0.0),  # No overlap
    ]

    for pred, expected, approx_score in tests:
        score = compute_f1(pred, expected)
        status = "✓" if abs(score - approx_score) < 0.1 else "✗"
        print(f"  {status} F1('{pred}', '{expected}') = {score:.2f} (expected: ~{approx_score:.2f})")


def test_rouge_l():
    """Test ROUGE-L computation"""
    print("\nTesting compute_rouge_l()...")

    tests = [
        ("The answer is 42", "The answer is 42", 1.0),
        ("The quick brown fox", "quick brown", 0.5),  # Partial match
        ("completely different", "answer text", 0.0),  # No match
    ]

    for pred, expected, approx_score in tests:
        score = compute_rouge_l(pred, expected)
        status = "✓" if abs(score - approx_score) < 0.3 else "✗"
        print(f"  {status} ROUGE-L('{pred}', '{expected}') = {score:.2f} (expected: ~{approx_score:.2f})")


if __name__ == "__main__":
    print("=" * 60)
    print("KILT Metrics Unit Tests")
    print("=" * 60)

    test_normalize_answer()
    test_exact_match()
    test_f1()
    test_rouge_l()

    print("\n" + "=" * 60)
    print("Tests completed!")
    print("=" * 60)