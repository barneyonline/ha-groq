"""Regression tests for change routing."""

import pytest

from scripts.ci_checks import FULL, MANIFEST, select, version_only


@pytest.mark.parametrize(
    "path",
    [
        "custom_components/groq/api.py",
        "devtools/docker/Dockerfile",
        "unexpected",
        MANIFEST,
    ],
)
def test_risky_changes_run_everything(path):
    assert select(["README.md", path]) == FULL
    assert select([]) == FULL


def test_union_and_locales():
    assert select(["AGENTS.md", "CONTRIBUTING.md"]) == {"spelling"}
    assert select(["docs/example.md", "tests/scripts/test_example.py"]) == {
        "spelling",
        "quality",
        "scripts",
    }
    locale = "custom_components/groq/translations/"
    focused = {"quality", "translations", "hacs", "hassfest"}
    assert select([locale + "fr.json"]) == focused
    assert select([locale + "en.json"]) == focused | {"spelling"}
    assert select([MANIFEST, "CHANGELOG.md"], True) == {
        "quality",
        "hacs",
        "hassfest",
        "spelling",
    }


@pytest.mark.parametrize(
    "candidate",
    [
        "invalid",
        "[]",
        "{}",
        '{"version":1}',
        '{"version":"  "}',
        '{"version":"2","dependencies":[]}',
    ],
)
def test_invalid_or_changed_manifest_runs_full(candidate):
    assert not version_only('{"version":"1"}', candidate)
    assert version_only('{"version":"1"}', '{"version":"2"}')


def test_workflow_outputs(monkeypatch, tmp_path):
    from scripts import ci_checks

    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("BASE_SHA", "base")
    monkeypatch.setenv("HEAD_SHA", "head")
    responses = iter(
        [
            b"common",
            f"{MANIFEST}\0CHANGELOG.md\0".encode(),
            b'{"version":"1"}',
            b'{"version":"2"}',
        ]
    )
    monkeypatch.setattr(ci_checks, "git", lambda *args: next(responses))
    ci_checks.main()
    values = dict(line.split("=") for line in output.read_text().splitlines())
    assert values.keys() == ci_checks.ALL
    assert {job for job in values if values[job] == "true"} == {
        "quality",
        "spelling",
        "hacs",
        "hassfest",
    }
    output.unlink()
    monkeypatch.setenv("EVENT_NAME", "push")
    ci_checks.main()
    assert {
        line.split("=")[0]
        for line in output.read_text().splitlines()
        if line.endswith("=true")
    } == FULL


def test_compatibility_can_only_skip_matching_pr_environments():
    import subprocess
    from pathlib import Path
    import yaml

    jobs = yaml.safe_load(
        (Path(__file__).parents[2] / ".github/workflows/tests.yml").read_text()
    )["jobs"]
    steps = jobs["compatibility"]["steps"]
    compare = next(step["run"] for step in steps if step.get("id") == "packages")
    assert 'GITHUB_EVENT_NAME" == pull_request' in compare
    assert "git rev-parse HEAD^{tree}" in compare
    assert "pip freeze --all" in compare
    assert (
        next(step["if"] for step in steps if step.get("id") == "pytest")
        == "steps.packages.outputs.identical != 'true'"
    )
    for job in jobs.values():
        for step in job.get("steps", []):
            if script := step.get("run"):
                subprocess.run(["bash", "-n"], input=script, text=True, check=True)
