"""Exercise local validation without launching nested Docker containers."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def checkout(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(Path(__file__).parents[2] / "scripts/validate", scripts)
    for command in ("test", "strict-typing"):
        tool = scripts / command
        tool.write_text('#!/bin/sh\necho "$0 $*" >> calls\n')
        tool.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    modules = tmp_path / "custom_components/groq"
    modules.mkdir(parents=True)
    for name in ("api", "tts"):
        (modules / f"{name}.py").touch()
    return tmp_path


def test_reuses_full_suite(checkout):
    subprocess.run(
        [
            "scripts/validate",
            "custom_components/groq/api.py",
            "custom_components/groq/tts.py",
        ],
        cwd=checkout,
        check=True,
    )
    calls = (checkout / "calls").read_text()
    assert calls.count("-m pytest") == 1
    assert "--cov-fail-under=100" in calls
    assert (
        "coverage report -m --include=custom_components/groq/api.py,custom_components/groq/tts.py --fail-under=100"
        in calls
    )


def test_invalid_module_stops_before_checks(checkout):
    result = subprocess.run(["scripts/validate", "../api.py"], cwd=checkout)
    assert result.returncode == 2
    assert not (checkout / "calls").exists()


def test_discovery_includes_local_changes(checkout, monkeypatch):
    monkeypatch.setenv("VALIDATION_BASE", "HEAD")
    subprocess.run(
        ["git", "add", "custom_components/groq/api.py"], cwd=checkout, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-m",
            "Base",
        ],
        cwd=checkout,
        check=True,
    )
    (checkout / "custom_components/groq/api.py").write_text("# edit")
    subprocess.run(["scripts/validate"], cwd=checkout, check=True)
    assert (
        "--include=custom_components/groq/api.py,custom_components/groq/tts.py"
        in (checkout / "calls").read_text()
    )
