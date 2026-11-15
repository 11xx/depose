"""`--skips-fail` and `--landing-cases`, witnessed by running pytest on small modules the way a gate runs it."""
import subprocess
import sys

import pytest

import support

WORKERS = {"one-process": ("-p", "no:xdist"), "two-workers": ("-n", "2")}
SKIPPING = {
    "test_present.py": "def test_present():\n    pass\n",
    "test_skips_itself.py": "import pytest\n\n\ndef test_skips_itself():\n    pytest.skip('a test says so')\n",
    "test_skips_at_collection.py": "import pytest\n\npytest.skip('a module says so', allow_module_level=True)\n",
}
MATRIX = '''import pytest


@pytest.mark.landing_cases({named!r})
@pytest.mark.parametrize("case", ["first", "second", "third"])
def test_named_cases(case):
    assert case == "second"


@pytest.mark.parametrize("case", ["first", "second"])
def test_every_case(case):
    pass
'''


def run(directory, command_timeout, modules, *options):
    for name, text in modules.items():
        (directory / name).write_text(text)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "support.skips",
                           "-p", "support.landing", "--rootdir", str(directory), "-c", "/dev/null", *options,
                           str(directory)],
                          env={"PYTHONPATH": str(support.TESTS), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                          timeout=command_timeout)


@pytest.mark.parametrize("workers", WORKERS)
def test_skips_fail_fails_a_test_that_skips_and_a_module_that_skips_at_collection(tmp_path, command_timeout, workers):
    result = run(tmp_path, command_timeout, SKIPPING, "--skips-fail", "--continue-on-collection-errors",
                 *WORKERS[workers])
    assert result.returncode != 0, result.stdout + result.stderr
    assert "skipped in a run where skips fail: Skipped: a test says so" in result.stdout
    assert "skipped in a run where skips fail: Skipped: a module says so" in result.stdout
    assert "skipped" not in result.stdout.splitlines()[-1]


def test_without_skips_fail_a_skip_stays_a_skip(tmp_path, command_timeout):
    result = run(tmp_path, command_timeout, SKIPPING, *WORKERS["one-process"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 2 skipped" in result.stdout


def test_landing_cases_runs_a_marked_matrix_on_its_named_cases_alone(tmp_path, command_timeout):
    modules = {"test_matrix.py": MATRIX.format(named="second")}
    landing = run(tmp_path, command_timeout, modules, "--landing-cases", *WORKERS["two-workers"])
    assert landing.returncode == 0 and "3 passed" in landing.stdout, landing.stdout + landing.stderr
    whole = run(tmp_path, command_timeout, modules, *WORKERS["one-process"])
    assert whole.returncode == 1 and "2 failed, 3 passed" in whole.stdout, whole.stdout + whole.stderr


@pytest.mark.parametrize("workers", WORKERS)
def test_landing_cases_refuses_a_name_no_case_has(tmp_path, command_timeout, workers):
    result = run(tmp_path, command_timeout, {"test_matrix.py": MATRIX.format(named="fourth")}, "--landing-cases",
                 *WORKERS[workers])
    assert result.returncode == 1, result.stdout + result.stderr
    assert "landing_cases names cases that do not exist: ['fourth']" in result.stdout
    assert "3 errors" in result.stdout.splitlines()[-1]
