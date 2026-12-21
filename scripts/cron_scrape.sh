#!/bin/bash
# Cron wrapper for GDELT news collection from its bulk GKG files (#392, D076; #393, D077)
# Reads every GKG file published since the last run (GDELT publishes one every 15 minutes),
# oldest first, then scrapes pending articles. Free, no API key.
#
# Schedule: hourly at minute 35 (scripts/setup_cron.sh), about 4 files per run.
# Wall clock: the run is sent SIGTERM after GDELT_WALL_CLOCK_SECONDS (default 3000, 50 minutes;
# read from this script's environment, not from the project's dotenv file: set it on its own line
# in the crontab above the job line, e.g. GDELT_WALL_CLOCK_SECONDS=1800, which setup_cron.sh leaves
# alone; not as a prefix on the job line, which install-scrape replaces)
# and SIGKILL 60 seconds later if it has not exited. On a host that stays awake a scheduled run
# therefore ends before the next starts; timeout's timer does not advance while the host is
# suspended, so a run that spans a suspend can outlive the next start (D077). A run stopped that
# way rolls back the file it was reading and releases the live lock; its collection_runs row
# stays `running` (D077).

set -e

# Get the directory where this script lives
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

# Create logs directory if it doesn't exist
mkdir -p "$PROJECT_DIR/logs"

# Log file with date
LOG_FILE="$PROJECT_DIR/logs/gdelt_$(date +%Y%m%d).log"

WALL_CLOCK_SECONDS="${GDELT_WALL_CLOCK_SECONDS:-3000}"
# Whole seconds only: timeout reads 0 as no limit, a suffix as another unit, and refuses the rest
if ! [[ "$WALL_CLOCK_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "GDELT collection not started: $(date), GDELT_WALL_CLOCK_SECONDS='$WALL_CLOCK_SECONDS' is not a positive whole number of seconds" >> "$LOG_FILE"
    exit 2
fi

echo "========================================" >> "$LOG_FILE"
echo "GDELT collection started: $(date)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

# timeout without --foreground signals the whole process group, so uv and Python both get it.
# --frozen --no-sync: zero network access at run time. --frozen alone still
# lets uv re-fetch the direct-URL spaCy model metadata; --no-sync skips the env
# sync so the early-morning cron run never touches DNS. See issues #45 and #51.
# set -e would end the script on a non-zero exit before the line that logs it (#387)
EXIT_CODE=0
timeout --kill-after=60 "$WALL_CLOCK_SECONDS" \
    ~/.local/bin/uv run --frozen --no-sync python scripts/collect_news.py \
    --source gdelt_gkg \
    --scrape-limit 50 \
    >> "$LOG_FILE" 2>&1 || EXIT_CODE=$?

case "$EXIT_CODE" in
    124) REASON=" (stopped at the wall-clock limit, ${WALL_CLOCK_SECONDS}s)" ;;
    137) REASON=" (SIGKILL: wall-clock backstop or out of memory)" ;;
    *) REASON="" ;;
esac
echo "GDELT collection finished: $(date), exit code: ${EXIT_CODE}${REASON}" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"

exit $EXIT_CODE
