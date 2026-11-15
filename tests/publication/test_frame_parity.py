import json
import os
import subprocess

import pytest



@pytest.mark.skipif(not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into native bundle verification")
def test_golden_bundles_verify_with_real_phonotope(native_case, command_timeout):
    case, directory, _, _ = native_case
    checked = subprocess.run([os.environ["PHONOTOPE_BIN"], "verify", str(directory), "--json"], capture_output=True, text=True,
                             timeout=command_timeout)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert json.loads(checked.stdout)["result"] == case["summary"]
