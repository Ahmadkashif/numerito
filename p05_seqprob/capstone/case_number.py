"""The firm's own nine-digit case number, built so it can't be anybody's tax number.

What it is: YY O 00 SSS C. Season, office, two fixed zeros, case, check digit.
It starts with 2, so it can't be an ITIN. Digits 4 and 5 are 00, which no
Social Security number has, so it can't be an SSN either.

Why it exists in a voice agent: the fixed parts and the check digit let the
agent repair one digit it misheard, and notice when it can't.
"""
from __future__ import annotations

import numpy as np

SEASONS = (24, 25, 26)
OFFICES = (1, 2, 3, 4)
CASES_PER_OFFICE = 1000
LENGTH = 9
ITIN_GROUPS = {*range(50, 66), *range(70, 89), *range(90, 93), *range(94, 100)}    # 4th and 5th digit of an ITIN
SETS = ("cases", "templates", "uniform")
SHORTEST, LONGEST = 4, 10
UNIFORM_LENGTHS = (4, 8)      # never 9 or 10 random digits: those could be somebody's SSN or phone number


# [S18] the check digit (Luhn): double every second digit from the right, add the digits up, reach a multiple of 10
def luhn_check_digit(body: str) -> str:
    total = 0
    for i, digit in enumerate(reversed(body)):
        value = int(digit) * (2 if i % 2 == 0 else 1)
        total += value - 9 if value > 9 else value
    return str(-total % 10)


def check_digit_ok(number: str) -> bool:
    return len(number) > 1 and luhn_check_digit(number[:-1]) == number[-1]


def make(season: int, office: int, case: int) -> str:
    body = f"{season:02d}{office}00{case:03d}"
    return body + luhn_check_digit(body)


def every_number() -> list[str]:
    return [make(s, o, c) for s in SEASONS for o in OFFICES for c in range(CASES_PER_OFFICE)]


def could_be_itin(number: str) -> bool:
    return len(number) == LENGTH and number[0] == "9" and int(number[3:5]) in ITIN_GROUPS


def could_be_ssn(number: str) -> bool:
    """SSNs never start with 000, 666 or 9, and have no all-zero group."""
    return (len(number) == LENGTH and number[0] != "9" and number[:3] not in ("000", "666")
            and number[3:5] != "00" and number[5:] != "0000")


def is_safe(number: str) -> bool:
    return not could_be_itin(number) and not could_be_ssn(number)


def split_numbers(rng: np.random.Generator, n_test: int) -> tuple[list[str], list[str]]:
    """(numbers for the language model, numbers for the calls), never overlapping."""
    numbers = every_number()
    order = rng.permutation(len(numbers))
    return [numbers[i] for i in order[n_test:]], [numbers[i] for i in order[:n_test]]


def uniform(rng: np.random.Generator) -> str:
    """No pattern at all: the control."""
    return "".join(map(str, rng.integers(0, 10, rng.integers(UNIFORM_LENGTHS[0], UNIFORM_LENGTHS[1] + 1))))


def template(rng: np.random.Generator) -> str:
    """Other numbers with a pattern: a 4-digit PIN that is a year, a 6-digit date, or a fictional 555-01xx phone."""
    kind = rng.integers(3)
    if kind == 0:
        return str(rng.integers(1940, 2011))
    if kind == 1:
        return f"{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}{rng.integers(24, 27):02d}"
    return f"{rng.choice(['212', '305', '415', '713'])}55501{rng.integers(0, 100):02d}"


def draw_set(name: str, rng: np.random.Generator, n: int) -> list[str]:
    """n numbers of one kind. For cases, take them from split_numbers instead when a model is trained too."""
    if name == "cases":
        return split_numbers(rng, n)[1]
    return [(template if name == "templates" else uniform)(rng) for _ in range(n)]
