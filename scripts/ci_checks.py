"""Choose checks from the complete PR diff, failing closed for unknown inputs."""

import json
import os
from pathlib import Path
import subprocess

FULL = {"checks", "compatibility", "hacs", "hassfest", "spelling", "quality"}
ALL = FULL | {"translations", "scripts"}
MANIFEST = "custom_components/groq/manifest.json"


def version_only(before: bytes | str, after: bytes | str) -> bool:
    """Require two valid versions and identical remaining fields."""
    try:
        old, new = json.loads(before), json.loads(after)
    except (ValueError, TypeError):
        return False
    for data in (old, new):
        if not isinstance(data, dict):
            return False
        version = data.pop("version", None)
        if not isinstance(version, str) or not version.strip():
            return False
    return json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)


def select(paths: list[str], release: bool = False) -> set[str]:
    if not paths:
        return FULL
    selected = set()
    for path in paths:
        if path in {
            "AGENTS.md",
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            ".github/pull_request_template.md",
        }:
            selected.add("spelling")
        elif path == "README.md":
            selected.update(("spelling", "quality", "hacs"))
        elif path.startswith("docs/") and path.endswith(".md"):
            selected.update(("spelling", "quality"))
        elif path == MANIFEST and release:
            selected.update(("quality", "hacs", "hassfest"))
        elif path.startswith("custom_components/groq/translations/") and path.endswith(
            ".json"
        ):
            selected.update(("translations", "quality", "hacs", "hassfest"))
            if Path(path).name.startswith("en"):
                selected.add("spelling")
        elif path.startswith("tests/scripts/") or path in {
            "scripts/issue_labeling.py",
            "scripts/package_candidate.py",
            "scripts/benchmark_runtime.py",
            "scripts/benchmark_tts_rate_limit.py",
        }:
            selected.update(("scripts", "spelling"))
        else:
            return FULL
    return selected


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def main() -> None:
    selected = FULL
    if os.environ["EVENT_NAME"] == "pull_request":
        head = os.environ["HEAD_SHA"]
        base = git("merge-base", os.environ["BASE_SHA"], head).decode().strip()
        paths = (
            git("diff", "--no-renames", "--name-only", "-z", base, head)
            .decode()
            .split("\0")[:-1]
        )
        release = False
        if MANIFEST in paths:
            try:
                release = version_only(
                    git("show", f"{base}:{MANIFEST}"), git("show", f"{head}:{MANIFEST}")
                )
            except subprocess.CalledProcessError:
                pass
        selected = select(paths, release)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for job in sorted(ALL):
            print(f"{job}={str(job in selected).lower()}", file=output)


if __name__ == "__main__":
    main()
