from uzalpha.normalize import normalize_og, to_condition, with_variant


def test_variants_normalize_to_turned_comma():
    for s in ["O'zbek", "O‘zbek", "O’zbek", "O`zbek", "Oʼzbek", "Oʻzbek"]:
        assert normalize_og(s) == "Oʻzbek"


def test_conditions():
    s = "Oʻzbekiston toʻgʻrisida shahar choy SHAHAR"
    assert to_condition(s, "old") == s
    assert to_condition(s, "old_apostrophe") == "O'zbekiston to'g'risida shahar choy SHAHAR"
    assert to_condition(s, "og_only") == "Özbekiston töğrisida shahar choy SHAHAR"
    assert to_condition(s, "new") == "Özbekiston töğrisida şahar çoy ŞAHAR"


def test_tutuq_after_other_letters_untouched():
    # the glottal stop after a vowel other than o is a different sign
    assert to_condition("ta’lim maʼno", "new") == "ta’lim maʼno"


def test_with_variant():
    assert with_variant("Oʻzbek", "apostrophe") == "O'zbek"
    assert with_variant("O'zbek", "turned_comma") == "Oʻzbek"
