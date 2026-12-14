"""Smoke tests - just make sure every demo/example script actually runs end to end."""

import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def _run(script):
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result


def test_demo_script_runs():
    result = _run(ROOT / "demo.py")
    assert result.returncode == 0, result.stderr
    assert len(result.stdout) > 0


@pytest.mark.parametrize("script", EXAMPLES, ids=[s.name for s in EXAMPLES])
def test_example_script_runs(script):
    result = _run(script)
    assert result.returncode == 0, result.stderr
    assert len(result.stdout) > 0


def test_there_is_at_least_one_example():
    assert len(EXAMPLES) >= 5
