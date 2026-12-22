"""No number this project can make belongs to a real person's tax record."""
import re

import numpy as np

from p05_seqprob.capstone import case_number as cn, tracker

REAL_ITIN = re.compile(r"9\d\d(5\d|6[0-5]|7\d|8[0-8]|9[0-2]|9[4-9])\d{4}")
REAL_SSN = re.compile(r"(?!000|666|9)\d{3}(?!00)\d{2}(?!0000)\d{4}")


def test_all_12000_case_numbers_are_safe():
    numbers = cn.every_number()
    assert len(numbers) == len(set(numbers)) == 12000
    for number in numbers:
        assert len(number) == 9 and cn.check_digit_ok(number) and cn.is_safe(number)
        assert not REAL_ITIN.fullmatch(number) and not REAL_SSN.fullmatch(number)


def test_the_guards_do_catch_real_shapes():
    assert cn.could_be_itin("900700000") and not cn.could_be_itin("900930000") and not cn.could_be_itin("900000000")
    assert cn.could_be_ssn("123456789") and not cn.could_be_ssn("123006789")


def test_other_sets_are_safe_too():
    rng = np.random.default_rng(0)
    for name in ("templates", "uniform"):
        for number in cn.draw_set(name, rng, 5000):
            assert cn.SHORTEST <= len(number) <= cn.LONGEST and cn.is_safe(number)


def test_check_digit_catches_every_single_wrong_digit():
    number = cn.make(25, 3, 417)
    for i in range(9):
        for d in "0123456789":
            assert cn.check_digit_ok(number[:i] + d + number[i + 1:]) == (d == number[i])


def test_language_model_never_sees_a_test_number():
    fit, calls = cn.split_numbers(np.random.default_rng(1), 300)
    assert not set(fit) & set(calls) and len(fit) + len(calls) == 12000


def test_lookup_finds_misses_and_resists_sql():
    db = tracker.build(cn.every_number()[:50])
    case = tracker.all_cases(db)[3]
    assert tracker.look_up(db, case.number) == case
    assert tracker.look_up(db, "261009999") is None
    assert tracker.look_up(db, "' OR '1'='1") is None
    assert case.name not in case.sentence() and case.name not in case.sentence("es")
