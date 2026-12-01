import subprocess

import pytest


@pytest.fixture(scope="session", autouse=True)
def runs_are_fresh() -> None:
    result = subprocess.run(
        ["dvc", "status", "--quiet"],  # noqa: S607
        check=False,
    )
    if result.returncode != 0:
        pytest.fail("committed runs are stale; run `uv run dvc repro` first")
