from directions import directions_to_refine, directions_to_write


def test_refine_listed_only():
    assert directions_to_refine({"AB"}, False, False) == ("AB",)


def test_refine_both_with_loops_or_opposite():
    assert directions_to_refine({"AB"}, True, False) == ("AB", "BA")
    assert directions_to_refine({"AB"}, False, True) == ("AB", "BA")


def test_write_listed_only_by_default():
    assert directions_to_write({"BA"}, False) == {"BA"}


def test_write_both_when_opposite_stored():
    assert directions_to_write({"AB"}, True) == {"AB", "BA"}
