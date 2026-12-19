"""The collection cron wrappers log the exit code they return (#403) and the GDELT wrapper runs the
bulk path under a wall clock (#393, D077).

Each wrapper is copied into a temporary project tree (it derives PROJECT_DIR from its own
location, so a copy logs only into that tree) and run with a temporary HOME holding a stub
``~/.local/bin/uv`` that records its arguments and exits with a chosen code. The environment is
cron's minimal one, so a dependency on an interactive PATH would fail here. ``timeout`` is the real
coreutils binary. Nothing reaches the network or a database.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = {"cron_collect.sh": "collection_", "cron_scrape.sh": "gdelt_"}

# Records its arguments, one per line, then sleeps and exits as the environment says
STUB_UV = """#!/bin/bash
printf '%s\\n' "$@" > "$HOME/uv_args"
if [ -n "$STUB_SLEEP" ]; then sleep "$STUB_SLEEP"; fi
exit "${STUB_EXIT:-0}"
"""


def run_wrapper(tmp_path, name, *, exit_code=0, sleep=None, wall_clock=None):
    """Run a copy of scripts/<name> with the stub uv; its return code, log text and uv's argv."""
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    script = project / "scripts" / name
    shutil.copy2(REPO_ROOT / "scripts" / name, script)

    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    uv = home / ".local" / "bin" / "uv"
    uv.write_text(STUB_UV)
    uv.chmod(0o755)

    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "STUB_EXIT": str(exit_code)}
    if sleep is not None:
        env["STUB_SLEEP"] = str(sleep)
    if wall_clock is not None:
        env["GDELT_WALL_CLOCK_SECONDS"] = str(wall_clock)

    completed = subprocess.run(["/bin/bash", str(script)], env=env, capture_output=True, text=True, timeout=120)

    logs = list((project / "logs").glob(f"{WRAPPERS[name]}*.log"))
    assert len(logs) == 1, logs
    args_file = home / "uv_args"
    uv_args = args_file.read_text().splitlines() if args_file.exists() else None
    return completed.returncode, logs[0].read_text(), uv_args


@pytest.fixture
def real_logs_unchanged():
    """The real repository's logs/ is the same after the test as before it."""

    def snapshot():
        logs = REPO_ROOT / "logs"
        if not logs.exists():
            return None
        return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in logs.iterdir()}

    before = snapshot()
    yield
    assert snapshot() == before


@pytest.mark.parametrize("name", sorted(WRAPPERS))
@pytest.mark.parametrize("code", [0, 2])
def test_the_wrapper_returns_and_logs_uvs_exit_code(tmp_path, real_logs_unchanged, name, code):
    returncode, log, _ = run_wrapper(tmp_path, name, exit_code=code)

    assert returncode == code
    assert "finished: " in log
    assert log.rstrip().endswith(f"exit code: {code}")


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_the_wrapper_runs_uv_frozen_without_sync(tmp_path, real_logs_unchanged, name):
    """#51: no network resolution in the cron window."""
    _, _, uv_args = run_wrapper(tmp_path, name)

    assert uv_args[:4] == ["run", "--frozen", "--no-sync", "python"]
    assert uv_args[4] == "scripts/collect_news.py"


def test_the_gdelt_wrapper_runs_the_bulk_path(tmp_path, real_logs_unchanged):
    _, _, uv_args = run_wrapper(tmp_path, "cron_scrape.sh")

    flags = uv_args[5:]
    assert flags[flags.index("--source") + 1] == "gdelt_gkg"
    assert flags[flags.index("--scrape-limit") + 1] == "50"
    for doc_flag in ("--timespan", "--start-date", "--end-date", "--max-calls"):
        assert doc_flag not in flags


def test_the_gdelt_wrapper_stops_a_run_at_the_wall_clock_and_says_so(tmp_path, real_logs_unchanged):
    returncode, log, _ = run_wrapper(tmp_path, "cron_scrape.sh", sleep=30, wall_clock=1)

    assert returncode == 124
    assert "exit code: 124 (stopped at the wall-clock limit, 1s)" in log


def test_the_gdelt_wrapper_wall_clock_defaults_to_50_minutes_with_a_kill_backstop():
    """The bound D077 sets: 3000 s, then SIGKILL 60 s later, so a run ends before the next hourly one."""
    script = (REPO_ROOT / "scripts" / "cron_scrape.sh").read_text()

    assert 'WALL_CLOCK_SECONDS="${GDELT_WALL_CLOCK_SECONDS:-3000}"' in script
    # No --foreground: timeout must signal the whole process group, Python as well as uv
    assert 'timeout --kill-after=60 "$WALL_CLOCK_SECONDS" \\\n    ~/.local/bin/uv run' in script


def test_the_gdelt_job_is_scheduled_hourly_at_half_past():
    setup = (REPO_ROOT / "scripts" / "setup_cron.sh").read_text()

    assert 'SCRAPE_SCHEDULE="30 * * * *"' in setup


def test_the_wrapper_test_writes_only_inside_its_temporary_directories(tmp_path, real_logs_unchanged):
    run_wrapper(tmp_path, "cron_scrape.sh")

    written = {p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*")}
    assert written == {"project", "home"}
    assert not (Path(os.environ.get("HOME", "/nonexistent")) / "uv_args").exists()
