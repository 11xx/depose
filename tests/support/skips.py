"""`--skips-fail`: a run that owes every test it names reports a skip as a failure."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--skips-fail", action="store_true",
                     help="Report a skipped test or module as failed: the run owes every test it names.")


def failed(report, config):
    """Turn a skip into a failure, whether a test skipped itself or a module skipped at collection."""
    if report.skipped and config.getoption("--skips-fail") and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = f"skipped in a run where skips fail: {reason}"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    return failed((yield), item.config)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    return failed((yield), collector.config)
