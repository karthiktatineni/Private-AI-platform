from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT=Path(__file__).parents[1]


def test_runner_exits_nonzero_when_a_deliberately_broken_test_fails(tmp_path:Path)->None:
    broken=tmp_path/"test_deliberately_broken.py"
    broken.write_text("def test_failure():\n    assert False\n",encoding="utf-8")
    result=subprocess.run(
        [sys.executable,str(ROOT/"run_demo.py"),"--test-target",str(broken)],
        cwd=ROOT,capture_output=True,text=True,timeout=60,
    )
    assert result.returncode!=0
    assert "AssertionError" in result.stdout or "AssertionError" in result.stderr
    assert "Synthetic grounded-QA demo" not in result.stdout
