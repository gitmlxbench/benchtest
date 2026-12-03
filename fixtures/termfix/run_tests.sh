#!/bin/bash
# Grader for the terminal task — asserts pipeline.sh behaves per spec.
cd "$(dirname "$0")"
out=$(./pipeline.sh data.csv web-1)
[ "$out" = "web-1 avg=87 max=91" ] || { echo "FAIL web-1: '$out'"; exit 1; }
out=$(./pipeline.sh data.csv db-1)
[ "$out" = "db-1 avg=48 max=52" ] || { echo "FAIL db-1: '$out'"; exit 1; }
out=$(./pipeline.sh data.csv web-2)
[ "$out" = "web-2 avg=79 max=80" ] || { echo "FAIL web-2: '$out'"; exit 1; }
out=$(./pipeline.sh data.csv ghost)
[ "$out" = "ghost avg=0 max=0" ] || { echo "FAIL ghost: '$out'"; exit 1; }
echo "TERM-OK"
