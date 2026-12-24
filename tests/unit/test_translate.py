"""Tests for src/generation/translate.py (plan docs/plans/2026-12-06-translation-layer.md)."""
import hashlib

from src.generation.translate import SYSTEM, checked_translation


def test_the_prompt_is_the_benchmarked_one():
    assert hashlib.sha256(SYSTEM.encode()).hexdigest() == "3d95d6beb61c66f8f5085dd4d9444191b19bca8c4dbc5168dceebc0698fc1c60"


def test_clean_english_passes_stripped():
    assert checked_translation("  How many days of sick leave do I get?\n") == "How many days of sick leave do I get?"


def test_an_empty_translation_is_refused():
    assert checked_translation("") is None and checked_translation("   ") is None


def test_chinese_left_in_the_translation_is_refused():
    assert checked_translation("Can my boss deduct 工资?") is None


def test_a_malay_word_left_in_the_translation_is_refused():
    assert checked_translation("Boss potong gaji RM300 because I MC 2 days, can he do that one?") is None


def test_english_words_containing_lexicon_letters_pass():
    """Whole words only: 'kena' is refused, 'Kenanga' or 'cutie' are not Malay words."""
    assert checked_translation("Can Kenanga Bank cut my salary?") is not None
