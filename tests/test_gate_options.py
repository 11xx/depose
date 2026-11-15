"""`--skips-fail` and `--landing-cases`, witnessed by running pytest on small modules the way a gate runs it."""
import re
import subprocess
import sys

import pytest

import support

WORKERS = {"one-process": ("-p", "no:xdist"), "two-workers": ("-n", "2")}
MATRIX = '''import pytest


@pytest.mark.landing_cases({mark})
@pytest.mark.parametrize("case", ["first", "second", "third"])
def test_named_cases(case):
    assert case == "second"
'''
MODULES = {
    "test_present.py": "def test_present():\n    pass\n",
    "test_skips_itself.py": "import pytest\n\n\ndef test_skips_itself():\n    pytest.skip('a test says so')\n",
    "test_skips_at_collection.py": "import pytest\n\npytest.skip('a module says so', allow_module_level=True)\n",
    "test_matrix.py": MATRIX.format(mark='"second"') + '''

@pytest.mark.parametrize("case", ["first", "second"])
def test_every_case(case):
    pass
''',
    "test_unknown_name.py": MATRIX.format(mark='"fourth"'),
    "test_empty_mark.py": MATRIX.format(mark=""),
    "test_blank_mark.py": MATRIX.format(mark='""'),
    "test_number_mark.py": MATRIX.format(mark="2"),
    "test_keyword_mark.py": MATRIX.format(mark='"second", case="first"'),
}
MALFORMED = ("test_empty_mark.py", "test_blank_mark.py", "test_number_mark.py", "test_keyword_mark.py")


def run(directory, command_timeout, *options):
    """Run pytest on the modules and return its exit status, each reported outcome by test or module, and its output."""
    for name, text in MODULES.items():
        (directory / name).write_text(text)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "-p", "support.skips",
                             "-p", "support.landing", "--rootdir", str(directory), "-c", "/dev/null",
                             "--continue-on-collection-errors", *options, str(directory)], cwd=directory,
                            env={"PYTHONPATH": str(support.TESTS), "PATH": "/usr/bin:/bin"}, capture_output=True,
                            text=True, timeout=command_timeout)
    outcomes = {}
    for outcome, name in re.findall(r"^(PASSED|FAILED|ERROR|SKIPPED) (?:\[\d+\] )?(\S+?)(?::\d+:)?(?= |$)",
                                    result.stdout, re.MULTILINE):
        outcomes.setdefault(outcome, set()).add(name)
    return result.returncode, {key: sorted(names) for key, names in outcomes.items()}, result.stdout + result.stderr


@pytest.mark.parametrize("workers", WORKERS)
def test_a_gate_run_fails_every_skip_runs_named_cases_alone_and_refuses_marks_that_name_none(tmp_path, command_timeout,
                                                                                             workers):
    status, outcomes, output = run(tmp_path, command_timeout, "--skips-fail", "--landing-cases", *WORKERS[workers])
    assert status == 1, output
    # A skip is a failure, whether a test skips itself or a module skips when it is collected.
    assert "SKIPPED" not in outcomes and "skipped" not in output.splitlines()[-1], output
    assert "test_skips_itself.py::test_skips_itself" in outcomes["FAILED"], output
    assert "skipped in a run where skips fail: Skipped: a test says so" in output
    assert "test_skips_at_collection.py" in outcomes["ERROR"], output
    assert "skipped in a run where skips fail: Skipped: a module says so" in output
    # A marked matrix runs the case it names and no other; an unmarked one runs whole.
    assert outcomes["PASSED"] == ["test_matrix.py::test_every_case[first]", "test_matrix.py::test_every_case[second]",
                                  "test_matrix.py::test_named_cases[second]", "test_present.py::test_present"], output
    # A name no case has fails every case of its test.
    assert [name for name in outcomes["ERROR"] if "::" in name] == [
        f"test_unknown_name.py::test_named_cases[{case}]" for case in ("first", "second", "third")], output
    assert "landing_cases names cases that do not exist: ['fourth']" in output
    # A mark that cannot name a case is refused when its module is collected.
    assert set(MALFORMED) <= set(outcomes["ERROR"]), output
    assert output.count("landing_cases takes one or more case ids as non-empty strings") >= len(MALFORMED), output


def test_without_the_options_a_skip_stays_a_skip_and_every_case_of_a_marked_matrix_runs(tmp_path, command_timeout):
    status, outcomes, output = run(tmp_path, command_timeout, *WORKERS["one-process"])
    assert status == 1, output
    assert len(outcomes["SKIPPED"]) == 2 and "2 skipped" in output.splitlines()[-1], output
    for module in ("test_matrix.py", "test_unknown_name.py"):
        assert f"{module}::test_named_cases[second]" in outcomes["PASSED"], output
        assert {f"{module}::test_named_cases[first]", f"{module}::test_named_cases[third]"} <= set(outcomes["FAILED"]), output
    # A malformed mark is refused in every run, not only where cases are deselected.
    assert set(MALFORMED) <= set(outcomes["ERROR"]), output
