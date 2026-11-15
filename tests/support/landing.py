"""`--landing-cases`: a matrix that names its landing cases runs on those cases alone.

`@pytest.mark.landing_cases("id", ...)` on a parametrized test names the cases that witness its claims
on the landing path, one for each guarantee the matrix guards. Without the option every case runs.

A mark that cannot name a case (no arguments, a keyword, anything but a non-empty string) is refused when
its module is collected, in every run. A name no case has fails every case of that test. Either way a
mark cannot take a witness off the landing path unnoticed.
"""
import pytest

MISSING = pytest.StashKey[list]()


def pytest_addoption(parser):
    parser.addoption("--landing-cases", action="store_true",
                     help="Run a test marked `landing_cases` on the cases the mark names, and deselect its others.")


def pytest_configure(config):
    config.addinivalue_line("markers", "landing_cases(*ids): the cases of this matrix that run on the landing path; "
                                       "`--landing-cases` deselects its others")


def pytest_generate_tests(metafunc):
    marks = list(metafunc.definition.iter_markers("landing_cases"))
    for mark in marks:
        if mark.kwargs or not mark.args or not all(isinstance(case, str) and case for case in mark.args):
            raise pytest.UsageError(f"{metafunc.definition.nodeid}: landing_cases takes one or more case ids as "
                                    f"non-empty strings, not {mark.args!r} {mark.kwargs!r}")
    if len(marks) > 1:
        raise pytest.UsageError(f"{metafunc.definition.nodeid}: landing_cases is given once, with every case it names")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--landing-cases"):
        return
    cases = {}
    for item in items:
        if item.get_closest_marker("landing_cases"):
            cases.setdefault(item.nodeid.partition("[")[0], set()).add(item.callspec.id if hasattr(item, "callspec") else None)
    kept, deselected = [], []
    for item in items:
        mark = item.get_closest_marker("landing_cases")
        if mark is None:
            kept.append(item)
            continue
        missing = sorted(set(mark.args) - cases[item.nodeid.partition("[")[0]])
        if missing:
            item.stash[MISSING] = missing
        named = hasattr(item, "callspec") and item.callspec.id in mark.args
        (kept if named or missing else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def pytest_runtest_setup(item):
    if MISSING in item.stash:
        pytest.fail(f"landing_cases names cases that do not exist: {item.stash[MISSING]}", pytrace=False)
