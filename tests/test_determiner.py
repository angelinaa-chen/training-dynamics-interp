from tdi import determiner


def test_examples_balanced_and_end_at_determiner():
    ds = determiner.build_det_examples(40, 0)
    assert sum(d.number == "pl" for d in ds) == 20
    for d in ds:
        assert d.words[-1] in ("this", "these", "that", "those")
        assert (d.words[-1] in ("these", "those")) == (d.number == "pl")


def test_swap_changes_only_the_determiner_and_keeps_clean_labels():
    d = determiner.DetExample(["She", "looked", "at", "this"], "sg", ("book", "books"))
    clean, flipped = determiner._to_example(d), determiner._to_example(d, "pl")
    assert clean.words[:-1] == flipped.words[:-1] and flipped.words[-1] == "these"
    assert (clean.correct, clean.wrong) == (flipped.correct, flipped.wrong) == ("book", "books")
    assert determiner._to_example(determiner.DetExample(["a", "that"], "sg", ("x", "xs")), "pl").words[-1] == "those"
