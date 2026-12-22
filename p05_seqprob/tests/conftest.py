"""Skip, with a reason, the tests that need datasets or saved runs this computer does not have."""
from __future__ import annotations

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        pytest.skip(f"data missing: {error}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        pytest.skip(f"data missing: {error}")
