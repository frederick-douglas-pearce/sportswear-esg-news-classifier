"""The collection cron wrappers log the exit code they return (#403), the GDELT wrapper runs the
bulk path under a wall clock, and setup_cron.sh installs it hourly (#393, D077).

Each script is copied into a temporary project tree (the wrappers derive PROJECT_DIR from their own
location, so a copy logs only into that tree) and run with a temporary HOME holding a stub
``~/.local/bin/uv`` that records its arguments and exits with a chosen code, or with a stub
``crontab`` on PATH that keeps the crontab in a file. The environment is cron's minimal one, so a
dependency on an interactive PATH would fail here. ``timeout`` is the real coreutils binary.
Nothing reaches the network, a database, the real crontab or the real logs/.
"""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = {"cron_collect.sh": "collection_", "cron_scrape.sh": "gdelt_"}

# Records its arguments, one per line, prints a marker into the wrapper's log, then sleeps and
# exits as the environment says
STUB_UV = """#!/bin/bash
printf '%s\\n' "$@" > "$HOME/uv_args"
echo "stub uv ran: $STUB_NONCE"
if [ -n "$STUB_SLEEP" ]; then sleep "$STUB_SLEEP"; fi
exit "${STUB_EXIT:-0}"
"""

# A crontab kept in $CRONTAB_FILE: `crontab -l` prints it (exit 1 when there is none, as cron's
# does), `crontab -` replaces it with stdin once stdin has been read whole, as cron's does (a
# `crontab -l | ... | crontab -` pipeline must not see the file truncated under it)
STUB_CRONTAB = """#!/bin/bash
case "$1" in
    -l) [ -f "$CRONTAB_FILE" ] || exit 1; cat "$CRONTAB_FILE" ;;
    -) cat > "$CRONTAB_FILE.new" && mv "$CRONTAB_FILE.new" "$CRONTAB_FILE" ;;
    *) exit 2 ;;
esac
"""


def copy_script(tmp_path, name):
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True, exist_ok=True)
    script = project / "scripts" / name
    shutil.copy2(REPO_ROOT / "scripts" / name, script)
    return script


def run_wrapper(tmp_path, name, *, exit_code=0, sleep=None, wall_clock=None):
    """Run a copy of scripts/<name> with the stub uv: its return code, log text, uv's argv, nonce."""
    script = copy_script(tmp_path, name)
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    uv = home / ".local" / "bin" / "uv"
    uv.write_text(STUB_UV)
    uv.chmod(0o755)

    nonce = uuid.uuid4().hex
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "STUB_EXIT": str(exit_code), "STUB_NONCE": nonce}
    if sleep is not None:
        env["STUB_SLEEP"] = str(sleep)
    if wall_clock is not None:
        env["GDELT_WALL_CLOCK_SECONDS"] = str(wall_clock)

    completed = subprocess.run(["/bin/bash", str(script)], env=env, capture_output=True, text=True, timeout=120)

    logs = list((tmp_path / "project" / "logs").glob(f"{WRAPPERS[name]}*.log"))
    assert len(logs) == 1, logs
    args_file = home / "uv_args"
    uv_args = args_file.read_text().splitlines() if args_file.exists() else None
    return completed.returncode, logs[0].read_text(), uv_args, nonce


@pytest.mark.parametrize("name", sorted(WRAPPERS))
@pytest.mark.parametrize("code", [0, 2])
def test_the_wrapper_returns_and_logs_uvs_exit_code(tmp_path, name, code):
    returncode, log, _, _ = run_wrapper(tmp_path, name, exit_code=code)

    assert returncode == code
    assert "finished: " in log
    assert log.rstrip().endswith(f"exit code: {code}")


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_the_wrapper_runs_uv_frozen_without_sync(tmp_path, name):
    """#51: no network resolution in the cron window."""
    _, _, uv_args, _ = run_wrapper(tmp_path, name)

    assert uv_args[:5] == ["run", "--frozen", "--no-sync", "python", "scripts/collect_news.py"]


def test_the_gdelt_wrapper_runs_exactly_the_bulk_path_command(tmp_path):
    _, _, uv_args, _ = run_wrapper(tmp_path, "cron_scrape.sh")

    assert uv_args == [
        "run", "--frozen", "--no-sync", "python", "scripts/collect_news.py",
        "--source", "gdelt_gkg", "--scrape-limit", "50",
    ]


def test_the_gdelt_wrapper_stops_a_run_at_the_wall_clock_and_says_so(tmp_path):
    returncode, log, _, _ = run_wrapper(tmp_path, "cron_scrape.sh", sleep=30, wall_clock=1)

    assert returncode == 124
    assert log.rstrip().endswith("exit code: 124 (stopped at the wall-clock limit, 1s)")


def test_the_gdelt_wrapper_names_a_sigkill(tmp_path):
    """timeout passes a child's own status through, so a stub exiting 137 stands in for a SIGKILL."""
    returncode, log, _, _ = run_wrapper(tmp_path, "cron_scrape.sh", exit_code=137)

    assert returncode == 137
    assert log.rstrip().endswith("exit code: 137 (SIGKILL: wall-clock backstop or out of memory)")


@pytest.mark.parametrize("value", ["abc", "-5", "0", "1s", "50m", "3000 "])
def test_the_gdelt_wrapper_refuses_a_wall_clock_that_is_not_whole_seconds(tmp_path, value):
    """0 would disable timeout's limit, a suffix would change the unit, and the rest make timeout fail."""
    returncode, log, uv_args, _ = run_wrapper(tmp_path, "cron_scrape.sh", wall_clock=value)

    assert returncode == 2
    assert uv_args is None
    assert f"GDELT_WALL_CLOCK_SECONDS='{value}' is not a positive whole number of seconds" in log


def test_the_gdelt_wrapper_wall_clock_defaults_to_50_minutes_with_a_kill_backstop():
    """The bound D077 sets: SIGTERM at 3000 s, SIGKILL 60 s later. A text pin: process-group delivery
    and the 60 s backstop are not run here (the scope ruling on #413 declined a timing test)."""
    script = (REPO_ROOT / "scripts" / "cron_scrape.sh").read_text()

    assert 'WALL_CLOCK_SECONDS="${GDELT_WALL_CLOCK_SECONDS:-3000}"' in script
    # No --foreground: timeout must signal the whole process group, Python as well as uv
    assert 'timeout --kill-after=60 "$WALL_CLOCK_SECONDS" \\\n    ~/.local/bin/uv run' in script


def test_the_wrapper_writes_its_log_only_inside_its_copy(tmp_path):
    """The stub's marker reaches the copy's log and no file under the real logs/."""
    _, log, _, nonce = run_wrapper(tmp_path, "cron_scrape.sh")

    assert f"stub uv ran: {nonce}" in log
    real_logs = REPO_ROOT / "logs"
    if real_logs.exists():
        for path in real_logs.rglob("*"):
            if path.is_file():
                assert nonce not in path.read_text(errors="replace"), path


def run_setup(tmp_path, *args, crontab=None):
    """Run a copy of setup_cron.sh with the stub crontab: its stdout and the crontab after."""
    script = copy_script(tmp_path, "setup_cron.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "crontab"
    stub.write_text(STUB_CRONTAB)
    stub.chmod(0o755)
    crontab_file = tmp_path / "crontab.txt"
    if crontab is not None:
        crontab_file.write_text(crontab)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "CRONTAB_FILE": str(crontab_file)}
    completed = subprocess.run(["/bin/bash", str(script), *args], env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout, crontab_file.read_text() if crontab_file.exists() else ""


def scrape_script(tmp_path):
    return f"{tmp_path}/project/scripts/cron_scrape.sh"


def test_install_scrape_installs_the_hourly_entry(tmp_path):
    _, crontab = run_setup(tmp_path, "install-scrape")

    assert f"35 * * * * {scrape_script(tmp_path)}" in crontab.splitlines()


def test_install_scrape_replaces_an_entry_with_another_schedule(tmp_path):
    """The DOC API's 4x-daily entry, as installed before #393."""
    old = (
        "# ESG News GDELT - collect from GDELT + scrape (4x daily)\n"
        f"0 3,9,15,21 * * * {scrape_script(tmp_path)}\n"
        "0 2 * * * /elsewhere/backup_db.sh backup\n"
    )
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=old)

    lines = crontab.splitlines()
    assert "Replacing the installed GDELT job" in out
    assert f"35 * * * * {scrape_script(tmp_path)}" in lines
    assert [line for line in lines if "cron_scrape.sh" in line] == [f"35 * * * * {scrape_script(tmp_path)}"]
    assert "(4x daily)" not in crontab
    assert "0 2 * * * /elsewhere/backup_db.sh backup" in lines


def test_install_scrape_replaces_the_minute_30_entry(tmp_path):
    """The hourly :30 entry #393 installed, moved to :35 so a run does not ask for the file GDELT
    publishes that minute before it is served (#410)."""
    script = scrape_script(tmp_path)
    old = f"# ESG News GDELT - bulk GKG files + scrape (hourly)\n30 * * * * {script}\n"
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=old)

    assert replacement_listing(out) == [INDENT + f"30 * * * * {script}"]
    assert [line for line in crontab.splitlines() if "cron_scrape.sh" in line] == [f"35 * * * * {script}"]


def test_install_scrape_leaves_the_current_entry_alone(tmp_path):
    _, first = run_setup(tmp_path, "install-scrape")
    out, second = run_setup(tmp_path, "install-scrape")

    assert "already installed" in out
    assert second == first


def test_install_scrape_replaces_an_old_entry_kept_beside_the_current_one(tmp_path):
    """A hand edit can leave both; the old one would keep running at its old times."""
    script = scrape_script(tmp_path)
    both = f"35 * * * * {script}\n0 3,9,15,21 * * * {script}\n"
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=both)

    assert "Replacing the installed GDELT job" in out
    assert [line for line in crontab.splitlines() if "cron_scrape.sh" in line] == [f"35 * * * * {script}"]


def test_install_scrape_keeps_a_wall_clock_line_of_its_own(tmp_path):
    """The override D077 names, placed as docs/COLLECTION.md and the cron_scrape.sh header say: its
    own line above the job line, which install-scrape leaves."""
    script = scrape_script(tmp_path)
    existing = f"GDELT_WALL_CLOCK_SECONDS=1800\n0 3,9,15,21 * * * {script}\n"
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=existing)

    lines = crontab.splitlines()
    assert lines[0] == "GDELT_WALL_CLOCK_SECONDS=1800"
    assert lines.index(f"35 * * * * {script}") > 0
    status, _ = run_setup(tmp_path, "status")
    assert "GDELT_WALL_CLOCK_SECONDS=1800" in status.splitlines()
    assert "GDELT:      ACTIVE (hourly at :35)" in status.splitlines()


def test_install_scrape_leaves_a_commented_out_line_and_adds_the_entry(tmp_path):
    """Cron ignores a comment line, so it is no installed job; with no live line it is kept."""
    script = scrape_script(tmp_path)
    commented = f"#0 3,9,15,21 * * * {script}\n"
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=commented)

    lines = crontab.splitlines()
    assert "Replacing" not in out
    assert f"#0 3,9,15,21 * * * {script}" in lines
    assert f"35 * * * * {script}" in lines


# How setup_cron.sh indents the crontab lines it lists under a label
INDENT = "            "


def replacement_listing(out):
    """The lines install-scrape prints from "Replacing the installed GDELT job:" to the removal."""
    lines = out.splitlines()
    start = lines.index("Replacing the installed GDELT job:")
    end = lines.index("✓ GDELT job removed.")
    return lines[start + 1:end]


def test_install_scrape_leaves_one_entry_where_there_were_two(tmp_path):
    script = scrape_script(tmp_path)
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=f"35 * * * * {script}\n35 * * * * {script}\n")

    assert replacement_listing(out) == [INDENT + f"35 * * * * {script}", INDENT + f"35 * * * * {script}"]
    assert [line for line in crontab.splitlines() if "cron_scrape.sh" in line] == [f"35 * * * * {script}"]


def test_install_scrape_replaces_a_prefix_on_the_job_line(tmp_path):
    """The form the docs warn against: install-scrape writes the plain entry and the prefix is gone."""
    script = scrape_script(tmp_path)
    prefixed = f"35 * * * * GDELT_WALL_CLOCK_SECONDS=1800 {script}\n"
    out, crontab = run_setup(tmp_path, "install-scrape", crontab=prefixed)

    assert replacement_listing(out) == [INDENT + f"35 * * * * GDELT_WALL_CLOCK_SECONDS=1800 {script}"]
    assert [line for line in crontab.splitlines() if "cron_scrape.sh" in line] == [f"35 * * * * {script}"]
    assert "GDELT_WALL_CLOCK_SECONDS" not in crontab


ACTIVE = "GDELT:      ACTIVE (hourly at :35)"
NOT_INSTALLED = "GDELT:      NOT INSTALLED"
NOT_AS_WRITTEN = "GDELT:      NOT AS INSTALL-SCRAPE WRITES IT:"
REMEDY = INDENT + "run ./scripts/setup_cron.sh install-scrape to replace it"


@pytest.mark.parametrize(
    "entry, expected",
    [
        ("35 * * * * {script}", [ACTIVE]),
        ("#0 3,9,15,21 * * * {script}\n35 * * * * {script}", [ACTIVE]),
        ("  \t# 0 3,9,15,21 * * * {script}\n35 * * * * {script}", [ACTIVE]),
        ("#0 3,9,15,21 * * * {script}", [NOT_INSTALLED]),
        ("  \t# 0 3,9,15,21 * * * {script}", [NOT_INSTALLED]),
        ("0 3,9,15,21 * * * {script}", [NOT_AS_WRITTEN, INDENT + "0 3,9,15,21 * * * {script}", REMEDY]),
        ("30 * * * * {script}", [NOT_AS_WRITTEN, INDENT + "30 * * * * {script}", REMEDY]),
        (
            "35 * * * * {script}\n0 3,9,15,21 * * * {script}",
            [NOT_AS_WRITTEN, INDENT + "35 * * * * {script}", INDENT + "0 3,9,15,21 * * * {script}", REMEDY],
        ),
        (
            "35 * * * * {script}\n35 * * * * {script}",
            [NOT_AS_WRITTEN, INDENT + "35 * * * * {script}", INDENT + "35 * * * * {script}", REMEDY],
        ),
        (
            "35 * * * * GDELT_WALL_CLOCK_SECONDS=1800 {script}",
            [NOT_AS_WRITTEN, INDENT + "35 * * * * GDELT_WALL_CLOCK_SECONDS=1800 {script}", REMEDY],
        ),
        (None, [NOT_INSTALLED]),
    ],
    ids=["current", "current-beside-comment", "current-beside-indented-comment", "comment-only",
         "indented-comment-only", "old-schedule", "minute-30-schedule", "current-beside-old", "duplicate", "prefix-on-job-line",
         "absent"],
)
def test_status_reports_the_installed_gdelt_schedule(tmp_path, entry, expected):
    """The whole GDELT block of status, from its label to the next job's line."""
    script = scrape_script(tmp_path)
    crontab = entry.format(script=script) + "\n" if entry else None
    out, _ = run_setup(tmp_path, "status", crontab=crontab)

    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("GDELT:"))
    end = next(i for i, line in enumerate(lines) if line.startswith("Monitoring:"))
    assert lines[start:end] == [line.format(script=script) for line in expected]
