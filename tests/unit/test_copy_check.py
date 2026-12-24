from src.evaluation.copy_check import demonstration_copies

DEMO = "Leave you have not taken within 12 months after the year of service lapses [1]."


def test_eight_word_sequence_is_reported():
    answer = "Note that leave you have not taken within 12 months is lost [2]."
    assert demonstration_copies(answer, [DEMO]) == ["leave you have not taken within 12 months"]


def test_seven_words_are_not_enough():
    assert demonstration_copies("Leave you have not taken within 12 days.", [DEMO]) == []


def test_case_punctuation_and_markers_ignored():
    answer = "LEAVE you have [3] not taken, within 12 months after the year!"
    assert demonstration_copies(answer, [DEMO]) == ["leave you have not taken within 12 months after the year"]


def test_separate_copies_reported_separately_and_nothing_for_none():
    demo = "one two three four five six seven eight. alpha beta gamma delta epsilon zeta eta theta"
    answer = "one two three four five six seven eight and then alpha beta gamma delta epsilon zeta eta theta"
    assert demonstration_copies(answer, [demo]) == ["one two three four five six seven eight",
                                                    "alpha beta gamma delta epsilon zeta eta theta"]
    assert demonstration_copies(None, [demo]) == []
