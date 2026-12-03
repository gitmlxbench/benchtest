#!/bin/bash
# report.sh — usage: ./pipeline.sh <csv-file> <host>
# Prints "<host> avg=<integer> max=<integer>" computed from the CSV's cpu
# column for the given host. BUGGY (3 bugs).
set -u
csv="${1:-}"
host="${2:-}"
[ -f "$csv" ] || { echo "no such file: $csv" >&2; exit 1; }

# BUG 1: cpu is field 4 (ts,host,region,cpu) — this reads field 3
vals=$(awk -F, -v h="$host" '$2 == h { s += $3; n++; if ($3 > m) m = $3 } END { printf "%d %d %d\n", s, n, m }' "$csv")
read -r sum n max <<< "$vals"

# BUG 2: integer average must round, not floor
avg=$(( sum / n ))

# BUG 3: when a host has no rows this crashes with div-by-zero instead of
# printing "<host> avg=0 max=0"
echo "$host avg=$avg max=$max"
